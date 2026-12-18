"""엣지 탐색: 사전 등록한 후보를 같은 워크포워드·DSR 절차로 검증한다.

후보 (파라미터 범위는 실행 전에 고정, 시도 수는 모두 DSR 에 반영):
- 일 단위 포트폴리오: tsmom_daily, xsmom_daily, funding_carry, funding_arb
- 종목별 엔진: trend_ema 를 4시간봉·일봉으로 (보유 기간을 늘려 비용 비중 축소)

DSR 은 두 가지로 보고한다: 전략군 안의 시도 수만 반영 / 이번 탐색 전체 시도 수 반영(더 엄격).
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from scalp_agent.backtest.charts import plot_equity
from scalp_agent.backtest.engine import CostModel
from scalp_agent.backtest.portfolio import build_panel, walk_forward_weights
from scalp_agent.backtest.portfolio_strategies import STRATEGIES
from scalp_agent.backtest.resample import resample_bars
from scalp_agent.backtest.stats import deflated_sharpe, sharpe
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.walkforward import raw_trades_for_grid, walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.store import ParquetStore, load_bars

START, END = "2024-01-01", "2026-11-30"
SPOT_MAP = {"1000PEPEUSDT": "PEPEUSDT", "1000SHIBUSDT": "SHIBUSDT", "1000BONKUSDT": "BONKUSDT"}


def load_spot(symbols: list[str], store: ParquetStore) -> dict[str, pd.Series]:
    from scalp_agent.data.binance_vision import BinanceVision

    out = {}
    bv = BinanceVision()
    try:
        for s in symbols:
            cached = store.load("spot_kline", s, "D", category="spot")
            if cached is None or cached.empty:
                cached = bv.spot_klines(SPOT_MAP.get(s, s), "D", START, END)
                if cached.empty:
                    continue
                store.upsert(cached, "spot_kline", s, "D", category="spot")
            out[s] = cached["close"]
    finally:
        bv.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="binance")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = ParquetStore(exchange=args.exchange)
    meta = json.loads((store.root / "backtest_universe.json").read_text())
    symbols = meta["core"] + meta["alts"]
    fees = load_fees()
    avg_slip = float(np.mean([fees.slip(s) for s in symbols]))
    perp_cost = fees.linear["taker"] + avg_slip
    spot_cost = fees.spot["taker"] + avg_slip
    bars = {s: load_bars(store, s, "60").loc[START:END] for s in symbols}
    panel = build_panel(bars, load_spot(symbols, store))

    out = RESULTS_DIR / f"edge_search_{args.exchange}"
    out.mkdir(parents=True, exist_ok=True)
    results, daily = [], {}

    # 1) 일 단위 포트폴리오 전략
    for strat in STRATEGIES:
        r = walk_forward_weights(strat, panel, perp_cost, spot_cost, START, END)
        logging.info("%s -> %s", strat.name, r.row["판정"])
        results.append((r.row, r.oos["net"], r.trial_sharpes, r.n_trials))
        daily[strat.name] = r.oos["net"]
        r.oos.to_parquet(out / f"oos_{strat.name}.parquet")

    # 2) 종목별 엔진: trend_ema 4시간봉·일봉
    cost = CostModel(taker=fees.linear["taker"], maker=fees.linear["maker"], slippage=fees.slip("default"))
    slip = {s: fees.slip(s) for s in symbols}
    for rule, label in (("4h", "trend_ema_4h"), ("1D", "trend_ema_1d")):
        rb = {s: resample_bars(b, rule) for s, b in bars.items()}
        raw = raw_trades_for_grid(REGISTRY["trend_ema"], rb)
        res = walk_forward(REGISTRY["trend_ema"], rb, 1, cost, "taker", slip, raw=raw)
        head = res.rows[0]
        t = res.oos_trades
        row = {
            "전략": label, "선택 파라미터(최빈)": head["선택 파라미터"], "시도 수(DSR N)": res.n_trials,
            "리밸런싱 일수": head["검증 거래 수"], "일 평균 회전율": None, "평균 노출": None,
            "연 수익(비용 전)": round(float((t["gross_ret"] + t["funding_ret"]).sum() / len(symbols) / (len(res.oos_daily) / 365)), 4) if len(t) else 0,
            "연 비용": round(float((t["gross_ret"] + t["funding_ret"] - t["net_ret"]).sum() / len(symbols) / (len(res.oos_daily) / 365)), 4) if len(t) else 0,
            "연 수익(순)": round(float(res.oos_daily.mean() * 365), 4),
            "월평균 수익률": head["월평균 수익률"], "월 30% 이상 달성 비율": head["월 30% 이상 달성 비율"],
            "연 샤프": head["연 샤프"], "DSR": head["DSR"], "최대 낙폭(실제)": head["최대 낙폭(실제)"],
            "최대 낙폭(MC95%)": head["최대 낙폭(MC95%)"], "판정": head["판정"].replace("검증 거래 수", "거래 수"),
        }
        logging.info("%s -> %s", label, row["판정"])
        results.append((row, res.oos_daily, res.trial_sharpes, res.n_trials))
        daily[label] = res.oos_daily

    # 3) 탐색 전체 시도 수로 DSR 다시 계산 (더 엄격)
    total_n = sum(n for *_, n in results)
    all_sr = np.concatenate([sr for _, _, sr, _ in results])
    rows = []
    for row, d, _, _ in results:
        row = dict(row)
        row["DSR(탐색 전체 N)"] = round(deflated_sharpe(d.to_numpy(), total_n, all_sr), 3)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # 4) 비교 기준: BTC 보유 (1배, 펀딩 차감)
    btc = (panel.ret["BTCUSDT"] - panel.funding["BTCUSDT"]).loc[daily[STRATEGIES[0].name].index]
    bench = {"연 수익": round(float(btc.mean() * 365), 4), "연 샤프": round(sharpe(btc), 2)}
    plot_equity({"검증 구간 (1배, 비용 차감)": daily}, out / "equity.png",
                f"엣지 탐색 후보 검증 구간 자산곡선 [{args.exchange} 데이터]")
    md = [f"# 엣지 탐색 결과 ({args.exchange} 데이터, 검증 구간 2025-01 ~ 2026-11)", "",
          f"- 탐색 전체 시도 수: {total_n}",
          f"- 비용: 선물 {perp_cost:.4%}/회전, 현물 {spot_cost:.4%}/회전 (테이커 + 평균 슬리피지)",
          f"- 비교 기준 BTC 1배 보유: 연 수익 {bench['연 수익']:.1%}, 연 샤프 {bench['연 샤프']}", "",
          df.to_markdown(index=False), "", "![자산곡선](equity.png)", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
