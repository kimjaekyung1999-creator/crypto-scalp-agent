"""기획안 '백테스트 작업 명세' 전체 실행: 전략 x 레버리지(1·3·5) x 비용 시나리오(테이커·메이커).

산출물 (results/<run_id>/):
- summary.csv     : 보고 양식 표 (전략·종목별)
- windows.json    : 워크포워드 구간별 선택 파라미터
- trades_*.parquet: 검증 구간 거래
- registry.json   : 총괄 에이전트가 매매안 '예상 수익률'에 쓰는 통계 (통과 전략만 실전 사용 가능)
- report.md       : 요약 보고서
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import pandas as pd

from scalp_agent.backtest.engine import CostModel
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.walkforward import raw_trades_for_grid, walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.store import ParquetStore, load_bars

log = logging.getLogger(__name__)


def run_backtests(symbols: list[str], strategies: list[str] | None = None,
                  leverages: tuple[float, ...] = (1, 3, 5), start: str = "2024-01-01",
                  end: str = "2026-11-30", store: ParquetStore | None = None,
                  bars_by_symbol: dict[str, pd.DataFrame] | None = None) -> dict:
    fees = load_fees()
    store = store or ParquetStore()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    slip = {s: fees.slip(s) for s in symbols}
    scenarios = {
        "taker": CostModel(taker=fees.linear["taker"], maker=fees.linear["maker"],
                           slippage=fees.slip("default")),
        "maker": CostModel(taker=fees.linear["taker"], maker=fees.linear["maker"],
                           slippage=fees.slip("default"), maker_entries=True),
    }
    all_rows, windows, registry = [], {}, {}
    for name in strategies or list(REGISTRY):
        strat = REGISTRY[name]
        if bars_by_symbol is None:
            bars = {s: load_bars(store, s, strat.timeframe).loc[start:end] for s in symbols}
        else:
            bars = bars_by_symbol
        log.info("%s: 파라미터 %d개 x 종목 %d개 신호 계산", name, len(strat.grid()), len(bars))
        raw = raw_trades_for_grid(strat, bars)
        for sc_name, cost in scenarios.items():
            for lev in leverages:
                res = walk_forward(strat, bars, lev, cost, sc_name, slip, raw=raw)
                all_rows.extend(res.rows)
                key = f"{name}|{sc_name}|{lev}"
                windows[key] = res.windows
                res.oos_trades.to_parquet(out / f"trades_{name}_{sc_name}_{lev:g}x.parquet")
                head = res.rows[0]
                t = res.oos_trades
                hold_h = ((t["exit_time"] - t["entry_time"]).dt.total_seconds() / 3600) if len(t) else pd.Series([0.0])
                registry[key] = {
                    "backtest_id": f"{run_id}:{key}", "strategy": name, "scenario": sc_name,
                    "leverage": lev, "passed": head["판정"].startswith("통과"),
                    "trades": head["검증 거래 수"], "win_rate": head["승률"],
                    "mean_pct": float(t["net_ret"].mean() * 100) if len(t) else 0.0,
                    "low_pct": float(t["net_ret"].quantile(0.05) * 100) if len(t) else 0.0,
                    "high_pct": float(t["net_ret"].quantile(0.95) * 100) if len(t) else 0.0,
                    "holding_hours_min": float(hold_h.quantile(0.25)),
                    "holding_hours_max": float(hold_h.quantile(0.75)),
                    "params": res.windows[-1]["params"] if res.windows else None,
                    "sharpe": head["연 샤프"], "dsr": head["DSR"],
                }
                log.info("%s %s %sx -> %s", name, sc_name, lev, head["판정"])
    summary = pd.DataFrame(all_rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    (out / "windows.json").write_text(json.dumps(windows, indent=2, ensure_ascii=False, default=str))
    (out / "registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False))
    (out / "report.md").write_text(render_report(summary, run_id, symbols, start, end), encoding="utf-8")
    return {"run_id": run_id, "dir": str(out), "summary": summary}


def render_report(summary: pd.DataFrame, run_id: str, symbols: list[str], start: str, end: str) -> str:
    port = summary[summary["종목"] == "ALL"].sort_values(["DSR", "연 샤프"], ascending=False)
    lines = [
        f"# 백테스트 보고서 {run_id}", "",
        f"- 기간: {start} ~ {end}, 종목: {', '.join(symbols)}",
        "- 검증: 학습 12개월 / 검증 3개월 워크포워드, 검증 구간만 이어 붙임",
        "- 순위는 DSR 기준 (수익률만 보고 고르면 우연히 맞은 파라미터를 고르게 됨)",
        "- 통과 기준: 검증 거래 300건 이상, 거래당 기대값 > 0, 연 샤프 1.5 이상, MDD 25% 이내, DSR 0.95 이상",
        "- 한계: 일별 수익률은 청산일 기준(보유 중 평가손익 미반영)이라 실제 MDD는 더 클 수 있음",
        "", "## 전 종목 합산", "", port.to_markdown(index=False), "",
    ]
    return "\n".join(lines)
