"""워크포워드 검증 (기획안 '4. 검증 방법', '5. 통과 기준').

1. 학습 12개월로 파라미터를 고르고 다음 3개월에 적용, 3개월씩 밀며 반복. 성과는 검증 구간만 이어 붙인다.
2. 시도한 파라미터 조합 수를 모두 기록하고 그 수로 Deflated Sharpe Ratio 를 계산한다.
3. 검증 구간 거래 순서를 1,000번 섞는 몬테카를로로 최대 낙폭 분포를 구한다.
4. 종목별 결과와 전 종목 합산 결과를 따로 보고한다.

파라미터는 전 종목 공통으로 고른다(종목별 최적화는 시도 횟수가 폭증해 과최적화 위험이 크다).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import MARKET, CostModel, ExecConfig, apply_costs, run_signals
from scalp_agent.backtest.stats import (
    DAYS_PER_YEAR,
    daily_returns_from_trades,
    deflated_sharpe,
    equity_curve,
    max_drawdown,
    monte_carlo_drawdown,
    monthly_returns,
    sharpe,
    trade_stats,
)
from scalp_agent.backtest.strategies.base import Strategy


@dataclass(frozen=True)
class PassCriteria:
    min_trades: int = 300
    min_exp_bp: float = 0.0
    min_sharpe: float = 1.5
    max_mdd: float = 0.25
    min_dsr: float = 0.95


@dataclass
class WFResult:
    strategy: str
    leverage: float
    scenario: str
    windows: list[dict]
    oos_trades: pd.DataFrame
    oos_daily: pd.Series
    symbol_daily: dict[str, pd.Series]
    n_trials: int
    trial_sharpes: np.ndarray
    rows: list[dict] = field(default_factory=list)


def param_key(p: dict) -> str:
    return json.dumps(p, sort_keys=True)


def raw_trades_for_grid(strategy: type[Strategy], bars_by_symbol: dict[str, pd.DataFrame],
                        grid: list[dict] | None = None, cfg: ExecConfig = MARKET) -> dict[str, pd.DataFrame]:
    """조합별 전 종목 거래 (비용 미반영). 지표는 인과적이라 전체 구간에 한 번만 계산해도 된다."""
    out = {}
    for p in grid or strategy.grid():
        parts = []
        for sym, bars in bars_by_symbol.items():
            sig = strategy.signals(bars, **p)
            parts.append(run_signals(bars, sig, sym, strategy.name, cfg))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for col in ("entry_time", "exit_time"):  # 거래 없는 종목과 합치면 object 형이 되므로 맞춰 둔다
            if col in df:
                df[col] = pd.to_datetime(df[col], utc=True)
        df.attrs["missed"] = sum(x.attrs.get("missed", 0) for x in parts)
        df.attrs["signals"] = sum(x.attrs.get("signals", 0) for x in parts)
        out[param_key(p)] = df
    return out


def portfolio_daily(trades: pd.DataFrame, symbols: list[str], start, end,
                    active: dict[str, tuple] | None = None) -> pd.Series:
    """종목별 동일 비중 슬리브(일 단위 리밸런싱)의 일별 수익률 평균.

    active[sym] = (첫 봉, 마지막 봉) 을 주면 상장 전·상장폐지 후 날짜는 평균에서 뺀다
    (아직 없는 종목을 수익률 0 으로 섞어 희석하지 않도록).
    """
    series = []
    for s in symbols:
        d = daily_returns_from_trades(trades[trades["symbol"] == s], start, end)
        if active and s in active:
            a, b = active[s]
            d = d.where((d.index >= pd.Timestamp(a).floor("D")) & (d.index <= pd.Timestamp(b).floor("D")))
        series.append(d)
    if not series:
        return pd.Series(dtype=float)
    return pd.concat(series, axis=1).mean(axis=1, skipna=True).fillna(0.0)


def make_windows(start: pd.Timestamp, end: pd.Timestamp, train_m: int = 12, test_m: int = 3) -> list[tuple]:
    wins = []
    ts = start
    while True:
        tr_end = ts + pd.DateOffset(months=train_m)
        te_end = min(tr_end + pd.DateOffset(months=test_m), end)
        if tr_end >= end:
            break
        wins.append((ts, tr_end, tr_end, te_end))
        ts = ts + pd.DateOffset(months=test_m)
    return wins


def _between(t: pd.DataFrame, a, b) -> pd.DataFrame:
    return t[(t["entry_time"] >= a) & (t["entry_time"] < b)] if len(t) else t


def walk_forward(
    strategy: type[Strategy],
    bars_by_symbol: dict[str, pd.DataFrame],
    leverage: float,
    cost: CostModel,
    scenario: str = "taker",
    slippage_by_symbol: dict[str, float] | None = None,
    raw: dict[str, pd.DataFrame] | None = None,
    train_months: int = 12,
    test_months: int = 3,
    min_train_trades: int = 30,
) -> WFResult:
    symbols = list(bars_by_symbol)
    start = min(b.index[0] for b in bars_by_symbol.values()).floor("D")
    end = max(b.index[-1] for b in bars_by_symbol.values()).ceil("D")
    active = {s: (b.index[0], b.index[-1]) for s, b in bars_by_symbol.items() if len(b)}
    raw = raw if raw is not None else raw_trades_for_grid(strategy, bars_by_symbol)
    costed = {k: apply_costs(t, cost, leverage, slippage_by_symbol) for k, t in raw.items()}

    # 조합별 일별 포트폴리오 수익률을 한 번만 계산해 두고 구간별로 잘라 쓴다
    daily = {k: portfolio_daily(t, symbols, start, end, active) for k, t in costed.items()}
    ntr = {k: (t.groupby(t["entry_time"].dt.floor("D")).size() if len(t) else pd.Series(dtype=int))
           for k, t in costed.items()}
    # 시도한 모든 조합의 전체 구간 샤프 (비연환산) -> DSR 의 분산 항
    trial_sr = np.array([sharpe(d, 1) for d in daily.values()])

    windows, oos_parts = [], []
    for tr_a, tr_b, te_a, te_b in make_windows(start, end, train_months, test_months):
        best_k, best_score = None, -np.inf
        for k in costed:
            n_train = ntr[k].loc[tr_a:tr_b - pd.Timedelta(days=1)].sum()
            if n_train < min_train_trades:
                continue
            score = sharpe(daily[k].loc[tr_a:tr_b - pd.Timedelta(days=1)])
            if score > best_score:
                best_k, best_score = k, score
        win = {"train": [str(tr_a.date()), str(tr_b.date())], "test": [str(te_a.date()), str(te_b.date())],
               "params": json.loads(best_k) if best_k else None, "train_sharpe": best_score}
        windows.append(win)
        if best_k is None:
            continue  # 학습 구간 거래가 부족하면 그 검증 구간은 쉰다
        oos = _between(costed[best_k], te_a, te_b).copy()
        oos["window"] = len(windows) - 1
        oos_parts.append(oos)

    oos_trades = pd.concat(oos_parts, ignore_index=True) if oos_parts else apply_costs(
        next(iter(raw.values())).iloc[0:0], cost, leverage)
    if windows:
        oos_a = pd.Timestamp(windows[0]["test"][0], tz="UTC")
        oos_b = pd.Timestamp(windows[-1]["test"][1], tz="UTC") - pd.Timedelta(days=1)
    else:
        oos_a, oos_b = start, end
    oos_daily = portfolio_daily(oos_trades, symbols, oos_a, oos_b, active)
    sym_daily = {s: daily_returns_from_trades(oos_trades[oos_trades["symbol"] == s], oos_a, oos_b)
                 for s in symbols}
    res = WFResult(strategy.name, leverage, scenario, windows, oos_trades, oos_daily, sym_daily,
                   len(costed), trial_sr)
    res.rows = summarize(res, symbols)
    return res


def _row(name, symbol, res: WFResult, trades: pd.DataFrame, daily: pd.Series, mc_scale: float,
         crit: PassCriteria) -> dict:
    ts = trade_stats(trades)
    mret = monthly_returns(daily) if len(daily) else pd.Series(dtype=float)
    eq = equity_curve(daily)
    mdd = max_drawdown(np.concatenate([[1.0], eq.to_numpy()]))
    mc = monte_carlo_drawdown(trades["eq_ret"].to_numpy() * mc_scale) if len(trades) else {"p95": 0.0}
    sr = sharpe(daily, DAYS_PER_YEAR)
    dsr = deflated_sharpe(daily.to_numpy(), res.n_trials, res.trial_sharpes)
    params = [w["params"] for w in res.windows if w["params"]]
    common = max({param_key(p): p for p in params}.items(), key=lambda kv: sum(param_key(p) == kv[0] for p in params))[1] if params else None
    fails = []
    if ts["trades"] < crit.min_trades:
        fails.append(f"거래수<{crit.min_trades}")
    if ts["exp_bp"] <= crit.min_exp_bp:
        fails.append("기대값<=0")
    if sr < crit.min_sharpe:
        fails.append(f"샤프<{crit.min_sharpe}")
    if mdd > crit.max_mdd:
        fails.append(f"MDD>{crit.max_mdd:.0%}")
    if dsr < crit.min_dsr:
        fails.append(f"DSR<{crit.min_dsr}")
    return {
        "전략": name, "종목": symbol, "레버리지": res.leverage, "비용": res.scenario,
        "선택 파라미터": json.dumps(common, ensure_ascii=False) if common else "",
        "검증 거래 수": ts["trades"], "승률": round(ts["win_rate"], 3),
        "손익비": round(ts["payoff"], 2) if np.isfinite(ts["payoff"]) else None,
        "거래당 기대값(bp)": round(ts["exp_bp"], 1),
        "월평균 수익률": round(float(mret.mean()), 4) if len(mret) else 0.0,
        "월 30% 이상 달성 비율": round(float((mret >= 0.30).mean()), 3) if len(mret) else 0.0,
        "연 샤프": round(sr, 2), "DSR": round(dsr, 3),
        "최대 낙폭(실제)": round(mdd, 3), "최대 낙폭(MC95%)": round(mc["p95"], 3),
        "청산 횟수": int(trades["liquidated"].sum()) if len(trades) else 0,
        "판정": "통과(B 이상)" if not fails else "탈락: " + ", ".join(fails),
    }


def summarize(res: WFResult, symbols: list[str], crit: PassCriteria = PassCriteria()) -> list[dict]:
    rows = [_row(res.strategy, "ALL", res, res.oos_trades, res.oos_daily, 1 / max(len(symbols), 1), crit)]
    positive = 0
    for s in symbols:
        t = res.oos_trades[res.oos_trades["symbol"] == s]
        r = _row(res.strategy, s, res, t, res.symbol_daily[s], 1.0, crit)
        positive += r["거래당 기대값(bp)"] > 0
        rows.append(r)
    if positive <= 2 and len(symbols) > 3:
        rows[0]["판정"] += " / 주의: 1~2개 종목에서만 플러스"
    return rows
