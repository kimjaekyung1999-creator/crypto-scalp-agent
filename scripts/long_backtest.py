"""장기 재검증 (2026-12-18 사전 고정).

- 유니버스: UNIVERSE_2021 (2021-01 초 시총 상위 25개, 생존 여부 무관. 상장폐지 종목 포함)
- 데이터: Binance USDⓈ-M 1시간봉·펀딩비 2020-01 ~ 2026-11 (OI 없음 -> OI 필터 조합은 신호 없음)
- 워크포워드: 12개월 학습 -> 3개월 검증, 검증 구간 2021-01 ~ 2026-11 (상승장 2021·2024, 하락장 2022·2025~2026 포함)
- 전략: 지금까지의 15개 전략군 전부, 같은 파라미터 범위. 1배, 테이커 비용
- 판정: 기획안 기준 그대로. DSR 은 전략군 / 누적 시도 수 두 가지
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from scalp_agent.backtest.charts import plot_equity
from scalp_agent.backtest.engine import CostModel
from scalp_agent.backtest.portfolio import build_panel, walk_forward_weights
from scalp_agent.backtest.portfolio_strategies import STRATEGIES
from scalp_agent.backtest.resample import resample_bars
from scalp_agent.backtest.stats import deflated_sharpe
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.strategies.edge2 import CANDIDATES_2
from scalp_agent.backtest.strategies.trend_ema import TrendEMA
from scalp_agent.backtest.walkforward import walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.binance_vision import UNIVERSE_2021
from scalp_agent.data.store import ParquetStore, load_bars

START, END = "2020-01-01", "2026-11-30"
PRIOR_TRIALS = 435
log = logging.getLogger("long")


def yearly(d: pd.Series) -> dict:
    return {f"{y}년": round(float((1 + g).prod() - 1), 3) for y, g in d.groupby(d.index.year)}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    store = ParquetStore(exchange="binance")
    fees = load_fees()
    raw = {s: b for s in UNIVERSE_2021 if len(b := load_bars(store, s, "60").loc[START:END])}
    slip = {s: fees.slip(s) for s in raw}
    cost = CostModel(taker=fees.linear["taker"], maker=fees.linear["maker"], slippage=fees.slip("default"))
    tf_cache = {"60": raw}

    def bars(tf):
        if tf not in tf_cache:
            tf_cache[tf] = {s: resample_bars(b, tf) for s, b in raw.items()}
        return tf_cache[tf]

    engine_jobs = [(n, s, s.timeframe) for n, s in REGISTRY.items()]
    engine_jobs += [("trend_ema_4h", TrendEMA, "4h"), ("trend_ema_1d", TrendEMA, "1D")]
    engine_jobs += [(n, s, s.timeframe) for n, s in CANDIDATES_2.items()]

    results = []  # (row, daily, trial_sharpes, n)
    for label, strat, tf in engine_jobs:
        res = walk_forward(strat, bars(tf), 1, cost, "taker", slip)
        h = res.rows[0]
        oos = res.oos_trades
        row = {"전략": label, "분류": "종목별", "시도 수": res.n_trials, "거래(리밸런싱) 수": h["검증 거래 수"],
               "거래당 기대값(bp)": h["거래당 기대값(bp)"], "연 수익(순)": round(float(res.oos_daily.mean() * 365), 4),
               "연 샤프": h["연 샤프"], "최대 낙폭": h["최대 낙폭(실제)"], "DSR": h["DSR"],
               "판정": h["판정"].split(" / ")[0], **yearly(res.oos_daily)}
        row["롱 기대값(bp)"] = round(float(oos.loc[oos.side == 1, "net_ret"].mean() * 1e4), 1) if len(oos) else None
        row["숏 기대값(bp)"] = round(float(oos.loc[oos.side == -1, "net_ret"].mean() * 1e4), 1) if len(oos) else None
        log.info("%s -> %s", label, row["판정"])
        results.append((row, res.oos_daily, res.trial_sharpes, res.n_trials))

    spot = {}
    for s in raw:
        sp = store.load("spot_kline", s, "D", category="spot")
        if sp is not None and len(sp):
            spot[s] = sp["close"]
    panel = build_panel(raw, spot)
    perp_cost = fees.linear["taker"] + float(np.mean(list(slip.values())))
    spot_cost = fees.spot["taker"] + float(np.mean(list(slip.values())))
    for strat in STRATEGIES:
        r = walk_forward_weights(strat, panel, perp_cost, spot_cost, START, END)
        row = {"전략": strat.name, "분류": "포트폴리오", "시도 수": r.n_trials, "거래(리밸런싱) 수": r.row["리밸런싱 일수"],
               "거래당 기대값(bp)": None, "연 수익(순)": r.row["연 수익(순)"], "연 샤프": r.row["연 샤프"],
               "최대 낙폭": r.row["최대 낙폭(실제)"], "DSR": r.row["DSR"], "판정": r.row["판정"], **yearly(r.oos["net"])}
        log.info("%s -> %s", strat.name, row["판정"])
        results.append((row, r.oos["net"], r.trial_sharpes, r.n_trials))

    run_n = sum(n for *_, n in results)
    total_n = PRIOR_TRIALS + run_n
    all_sr = np.concatenate([sr for _, _, sr, _ in results])
    rows = []
    for row, d, _, _ in results:
        row = dict(row)
        row["DSR(누적 N)"] = round(deflated_sharpe(d.to_numpy(), total_n, all_sr), 3)
        rows.append(row)
    df = pd.DataFrame(rows)
    years = [c for c in df.columns if c.endswith("년")]
    cols = ["전략", "분류", "시도 수", "거래(리밸런싱) 수", "거래당 기대값(bp)", "롱 기대값(bp)", "숏 기대값(bp)",
            "연 수익(순)", "연 샤프", "최대 낙폭", "DSR", "DSR(누적 N)", *sorted(years), "판정"]
    df = df[[c for c in cols if c in df.columns]]
    out = RESULTS_DIR / "long_backtest_binance"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    top = df.sort_values("연 샤프", ascending=False).head(6)["전략"].tolist()
    curves = {r["전략"]: d for r, d, _, _ in results if r["전략"] in top}
    plot_equity({"검증 구간 2021-01~2026-11 (1배, 비용 차감, 샤프 상위 6개)": curves}, out / "equity.png",
                "장기 재검증 자산곡선 [binance 데이터, 2021년 대형 코인 25개]")
    btc = (panel.ret["BTCUSDT"] - panel.funding["BTCUSDT"]).loc["2021-01-01":END]
    md = ["# 장기 재검증 (binance 데이터, 2021년 초 대형 코인 25개, 검증 2021-01~2026-11)", "",
          f"- 이번 시도 수 {run_n}, 누적 {total_n}",
          f"- 비교: BTC 1배 보유 연도별 {yearly(btc)}", "", df.to_markdown(index=False), "", "![자산곡선](equity.png)", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
