"""체결 방식별 비용 절감 실험: 같은 전략·같은 워크포워드에서 체결 방식만 바꿔 비교한다.

사용: python scripts/exec_experiment.py [--exchange binance] [--strategies trend_ema vol_breakout]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from scalp_agent.backtest.engine import MARKET, CostModel, ExecConfig
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.walkforward import raw_trades_for_grid, walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.store import ParquetStore, load_bars

MODES = {
    "A 시장가 (테이커)": (MARKET, "taker"),
    "B 낙관적 메이커 (비교용)": (MARKET, "naive"),
    "C 지정가 진입 1봉·미체결 포기 + 지정가 청산": (ExecConfig("limit", 0.0, 1, "miss", "limit", 0.0, 1), "kind"),
    "D 지정가 진입 1봉·미체결 시 시장가 + 지정가 청산": (ExecConfig("limit", 0.0, 1, "market", "limit", 0.0, 1), "kind"),
    "F 시장가 진입 + 지정가 청산": (ExecConfig("market", 0.0, 1, "miss", "limit", 0.0, 1), "kind"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--strategies", nargs="*", default=["trend_ema", "vol_breakout"])
    ap.add_argument("--leverage", type=float, default=1)
    ap.add_argument("--modes", nargs="*", help="모드 이름 첫 글자 (예: A F)")
    args = ap.parse_args()
    store = ParquetStore(exchange=args.exchange)
    meta = json.loads((store.root / "backtest_universe.json").read_text())
    symbols = meta["core"] + meta["alts"]
    fees = load_fees()
    slip = {s: fees.slip(s) for s in symbols}
    base = dict(taker=fees.linear["taker"], maker=fees.linear["maker"], slippage=fees.slip("default"))
    costs = {"taker": CostModel(**base), "naive": CostModel(**base, maker_entries=True),
             "kind": CostModel(**base, by_kind=True)}
    rows = []
    for name in args.strategies:
        strat = REGISTRY[name]
        bars = {s: load_bars(store, s, strat.timeframe).loc["2024-01-01":"2026-11-30"] for s in symbols}
        for label, (cfg, ck) in MODES.items():
            if args.modes and label[0] not in args.modes:
                continue
            raw = raw_trades_for_grid(strat, bars, cfg=cfg)
            res = walk_forward(strat, bars, args.leverage, costs[ck], ck, slip, raw=raw)
            t = res.oos_trades
            head = res.rows[0]
            sig = sum(r.attrs.get("signals", 0) for r in raw.values())
            miss = sum(r.attrs.get("missed", 0) for r in raw.values())
            rows.append({
                "전략": name, "체결 방식": label, "검증 거래 수": len(t),
                "미체결 비율": round(miss / sig, 3) if sig else 0.0,
                "메이커 진입 비율": round((t["entry_kind"] == "limit").mean(), 3) if len(t) else 0,
                "메이커 청산 비율": round((t["exit_kind"] == "limit").mean(), 3) if len(t) else 0,
                "비용 전(bp)": round(t["gross_ret"].mean() * 1e4, 1) if len(t) else 0,
                "비용(bp)": round((t["gross_ret"] + t["funding_ret"] - t["net_ret"]).mean() * -1e4, 1) if len(t) else 0,
                "순손익(bp)": round(t["net_ret"].mean() * 1e4, 1) if len(t) else 0,
                "연 샤프": head["연 샤프"], "DSR": head["DSR"], "MDD": head["최대 낙폭(실제)"], "판정": head["판정"],
            })
            print(rows[-1])
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / f"exec_experiment_{args.exchange}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.drop(columns=["판정"]).to_markdown(index=False))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
