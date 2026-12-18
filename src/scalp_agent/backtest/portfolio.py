"""포트폴리오(가중치) 백테스트: 여러 종목을 동시에 들고 일 단위로 리밸런싱하는 전략용.

종목별 엔진(engine.py)으로는 횡단면 전략(상위 매수·하위 매도)이나 펀딩비 차익을 다룰 수 없어 따로 둔다.

규칙
- 가중치 W[t] 는 t일 종가(UTC 24:00)까지의 정보로 정하고, t+1일 수익에 적용한다 (미래 정보 차단).
- 방향성 자산 수익 R = 선물 수익률 - 펀딩비 (롱은 양의 펀딩을 낸다, 숏은 받는다).
- 비용 = 회전율(|W[t] - W[t-1]| 합) x (수수료 + 슬리피지). 리밸런싱 사이 가중치 표류는 무시(근사).
- 총 노출 sum|W| <= 1 (1배). 레버리지는 결과를 배수로 키울 뿐이라 1배로 비교한다.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scalp_agent.backtest.indicators import daily_ohlc
from scalp_agent.backtest.stats import (
    DAYS_PER_YEAR,
    deflated_sharpe,
    equity_curve,
    max_drawdown,
    monte_carlo_drawdown,
    monthly_returns,
    sharpe,
)
from scalp_agent.backtest.walkforward import PassCriteria, make_windows


@dataclass
class Panel:
    close: pd.DataFrame      # 일 종가 (행: 날짜, 열: 종목)
    ret: pd.DataFrame        # 일 수익률
    funding: pd.DataFrame    # 그날 정산된 펀딩비 합 (롱 기준 지급률)
    oi: pd.DataFrame | None = None
    spot_ret: pd.DataFrame | None = None

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)


def build_panel(bars_by_symbol: dict[str, pd.DataFrame], spot_close: dict[str, pd.Series] | None = None) -> Panel:
    closes, fund, ois = {}, {}, {}
    for s, b in bars_by_symbol.items():
        d = daily_ohlc(b)
        closes[s] = d["close"]
        if "funding_rate" in b:
            fund[s] = b["funding_rate"].resample("1D").sum()
        if "open_interest" in b:
            ois[s] = b["open_interest"].resample("1D").last()
    close = pd.DataFrame(closes).sort_index()
    ret = close.pct_change()
    funding = pd.DataFrame(fund).reindex(close.index).fillna(0.0)
    oi = pd.DataFrame(ois).reindex(close.index) if ois else None
    spot_ret = None
    if spot_close:
        sc = pd.DataFrame(spot_close).reindex(close.index)
        spot_ret = sc.pct_change()
    return Panel(close, ret, funding, oi, spot_ret)


def portfolio_pnl(weights: pd.DataFrame, asset_ret: pd.DataFrame, cost_per_turnover: float) -> pd.DataFrame:
    """일별 손익 분해: gross(가격·펀딩 포함), cost, net, turnover."""
    w = weights.reindex(asset_ret.index).fillna(0.0)
    held = w.shift(1).fillna(0.0)  # t일 결정 -> t+1일 수익
    gross = (held * asset_ret.fillna(0.0)).sum(axis=1)
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turnover * cost_per_turnover
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover,
                         "exposure": w.abs().sum(axis=1)})


@dataclass
class WeightStrategy:
    name: str
    grade_target: str
    evidence: str
    param_space: dict[str, list]
    weights: Callable[[Panel, dict], pd.DataFrame]
    asset: str = "directional"  # "directional" | "basis_arb"

    def grid(self) -> list[dict]:
        import itertools

        keys = list(self.param_space)
        return [dict(zip(keys, v, strict=True)) for v in itertools.product(*self.param_space.values())]


def asset_returns(panel: Panel, kind: str) -> pd.DataFrame:
    if kind == "directional":
        return panel.ret - panel.funding
    if kind == "basis_arb":
        # 현물 매수 + 선물 매도 1단위: 펀딩 수취 + (현물 수익 - 선물 수익).
        # 자본 1 = 현물 0.5 + 선물 증거금 0.5 (선물 1배) -> 명목은 자본의 절반
        if panel.spot_ret is None:
            raise ValueError("현물 데이터가 필요하다")
        return 0.5 * (panel.funding + panel.spot_ret - panel.ret)
    raise ValueError(kind)


def cost_rate(kind: str, perp_cost: float, spot_cost: float) -> float:
    return perp_cost if kind == "directional" else 0.5 * (perp_cost + spot_cost)


@dataclass
class PortfolioWFResult:
    name: str
    windows: list[dict]
    oos: pd.DataFrame
    n_trials: int
    trial_sharpes: np.ndarray
    row: dict


def walk_forward_weights(strat: WeightStrategy, panel: Panel, perp_cost: float, spot_cost: float = 0.0,
                         start: str = "2024-01-01", end: str = "2026-11-30", extra_trials: int = 0,
                         extra_trial_sharpes: np.ndarray | None = None,
                         crit: PassCriteria | None = None) -> PortfolioWFResult:
    crit = crit or PassCriteria()
    R = asset_returns(panel, strat.asset).loc[start:end]
    c = cost_rate(strat.asset, perp_cost, spot_cost)
    pnl = {}
    for p in strat.grid():
        w = strat.weights(panel, p).loc[start:end]
        pnl[json.dumps(p, sort_keys=True)] = portfolio_pnl(w, R, c)
    trial_sr = np.array([sharpe(x["net"], 1) for x in pnl.values()])
    a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    windows, parts = [], []
    for tr_a, tr_b, te_a, te_b in make_windows(a, b):
        best_k, best = None, -np.inf
        for k, x in pnl.items():
            sc = sharpe(x["net"].loc[tr_a:tr_b - pd.Timedelta(days=1)])
            if sc > best:
                best_k, best = k, sc
        windows.append({"train": [str(tr_a.date()), str(tr_b.date())], "test": [str(te_a.date()), str(te_b.date())],
                        "params": json.loads(best_k), "train_sharpe": best})
        parts.append(pnl[best_k].loc[te_a:te_b - pd.Timedelta(days=1)])
    oos = pd.concat(parts)
    all_sr = trial_sr if extra_trial_sharpes is None else np.concatenate([trial_sr, extra_trial_sharpes])
    n_trials = len(pnl) + extra_trials
    daily = oos["net"]
    eq = equity_curve(daily)
    mdd = max_drawdown(np.concatenate([[1.0], eq.to_numpy()]))
    mret = monthly_returns(daily)
    sr = sharpe(daily, DAYS_PER_YEAR)
    dsr = deflated_sharpe(daily.to_numpy(), n_trials, all_sr)
    trades = int((oos["turnover"] > 1e-9).sum())
    mc = monte_carlo_drawdown(daily.to_numpy())
    fails = []
    if trades < crit.min_trades:
        fails.append(f"리밸런싱<{crit.min_trades}")
    if daily.mean() <= 0:
        fails.append("기대값<=0")
    if sr < crit.min_sharpe:
        fails.append(f"샤프<{crit.min_sharpe}")
    if mdd > crit.max_mdd:
        fails.append(f"MDD>{crit.max_mdd:.0%}")
    if dsr < crit.min_dsr:
        fails.append(f"DSR<{crit.min_dsr}")
    params = [json.dumps(w["params"], sort_keys=True) for w in windows]
    common = max(set(params), key=params.count) if params else ""
    row = {
        "전략": strat.name, "선택 파라미터(최빈)": common, "시도 수(DSR N)": n_trials,
        "리밸런싱 일수": trades, "일 평균 회전율": round(float(oos["turnover"].mean()), 3),
        "평균 노출": round(float(oos["exposure"].mean()), 2),
        "연 수익(비용 전)": round(float(oos["gross"].mean() * DAYS_PER_YEAR), 4),
        "연 비용": round(float(oos["cost"].mean() * DAYS_PER_YEAR), 4),
        "연 수익(순)": round(float(daily.mean() * DAYS_PER_YEAR), 4),
        "월평균 수익률": round(float(mret.mean()), 4), "월 30% 이상 달성 비율": round(float((mret >= 0.3).mean()), 3),
        "연 샤프": round(sr, 2), "DSR": round(dsr, 3), "최대 낙폭(실제)": round(mdd, 3),
        "최대 낙폭(MC95%)": round(mc["p95"], 3),
        "판정": "통과(B 이상)" if not fails else "탈락: " + ", ".join(fails),
    }
    return PortfolioWFResult(strat.name, windows, oos, n_trials, trial_sr, row)
