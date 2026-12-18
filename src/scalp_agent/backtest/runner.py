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

from scalp_agent.backtest.engine import MARKET, CostModel, ExecConfig
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.walkforward import raw_trades_for_grid, walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.store import ParquetStore, load_bars

log = logging.getLogger(__name__)


def run_backtests(symbols: list[str], strategies: list[str] | None = None,
                  leverages: tuple[float, ...] = (1, 3, 5), start: str = "2024-01-01",
                  end: str = "2026-11-30", store: ParquetStore | None = None,
                  bars_by_symbol: dict[str, pd.DataFrame] | None = None,
                  data_source: str = "bybit") -> dict:
    """data_source != 'bybit' 인 결과는 예비(대리) 백테스트로 표시하고 실전 레지스트리에서 제외된다."""
    fees = load_fees()
    store = store or ParquetStore()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ("" if data_source == "bybit" else f"_{data_source}")
    out = RESULTS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    slip = {s: fees.slip(s) for s in symbols}
    base = dict(taker=fees.linear["taker"], maker=fees.linear["maker"], slippage=fees.slip("default"))
    # taker: 전부 시장가 / limit: 지정가 진입(1봉 안에 가격이 뚫고 지나가야 체결, 못 채우면 시장가)
    #        + 시간·신호 청산도 지정가. 체결 종류대로 메이커/테이커 수수료 적용 (역선택 반영)
    scenarios = {
        "taker": (MARKET, CostModel(**base)),
        "limit": (ExecConfig("limit", 0.0, 1, "market", "limit", 0.0, 1), CostModel(**base, by_kind=True)),
    }
    all_rows, windows, registry = [], {}, {}
    daily_1x: dict[str, dict[str, pd.Series]] = {sc: {} for sc in scenarios}
    decomp: list[dict] = []
    for name in strategies or list(REGISTRY):
        strat = REGISTRY[name]
        if bars_by_symbol is None:
            bars = {s: load_bars(store, s, strat.timeframe).loc[start:end] for s in symbols}
        else:
            bars = bars_by_symbol
        log.info("%s: 파라미터 %d개 x 종목 %d개 신호 계산", name, len(strat.grid()), len(bars))
        for sc_name, (cfg, cost) in scenarios.items():
            raw = raw_trades_for_grid(strat, bars, cfg=cfg)
            for lev in leverages:
                res = walk_forward(strat, bars, lev, cost, sc_name, slip, raw=raw)
                all_rows.extend(res.rows)
                key = f"{name}|{sc_name}|{lev}"
                windows[key] = res.windows
                res.oos_trades.to_parquet(out / f"trades_{name}_{sc_name}_{lev:g}x.parquet")
                res.oos_daily.rename("ret").to_frame().to_parquet(out / f"daily_{name}_{sc_name}_{lev:g}x.parquet")
                if lev == min(leverages):
                    daily_1x[sc_name][name] = res.oos_daily
                    t0 = res.oos_trades
                    if len(t0):
                        decomp.append({"전략": name, "비용": sc_name, "거래 수": len(t0),
                                       "비용 전 손익(bp)": round(t0["gross_ret"].mean() * 1e4, 1),
                                       "펀딩비(bp)": round(t0["funding_ret"].mean() * 1e4, 1),
                                       "수수료+슬리피지(bp)": round((t0["gross_ret"] + t0["funding_ret"] - t0["net_ret"]).mean() * -1e4, 1),
                                       "순손익(bp)": round(t0["net_ret"].mean() * 1e4, 1)})
                head = res.rows[0]
                t = res.oos_trades
                hold_h = ((t["exit_time"] - t["entry_time"]).dt.total_seconds() / 3600) if len(t) else pd.Series([0.0])
                registry[key] = {
                    "backtest_id": f"{run_id}:{key}", "data_source": data_source, "strategy": name, "scenario": sc_name,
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
    from scalp_agent.backtest.charts import plot_equity, plot_monthly

    tag = "" if data_source == "bybit" else f" [예비: {data_source} 데이터]"
    lv = f"{min(leverages):g}x"
    plot_equity(daily_1x, out / "equity.png", f"검증 구간 자산곡선, 10종목 동일 비중, {lv}{tag}")
    plot_monthly(daily_1x["taker"], out / "monthly.png", f"월별 수익률 (테이커 비용, {lv}){tag}")
    (out / "report.md").write_text(render_report(summary, run_id, symbols, start, end, data_source,
                                                pd.DataFrame(decomp)), encoding="utf-8")
    return {"run_id": run_id, "dir": str(out), "summary": summary}


def render_report(summary: pd.DataFrame, run_id: str, symbols: list[str], start: str, end: str,
                  data_source: str = "bybit", decomp: pd.DataFrame | None = None) -> str:
    port = summary[summary["종목"] == "ALL"].sort_values(["DSR", "연 샤프"], ascending=False)
    warn = [] if data_source == "bybit" else [
        f"> **예비 백테스트 ({data_source})**: Bybit 이 아닌 데이터라 실전 레지스트리에 쓰지 않는다. "
        "수수료는 Bybit 비VIP 기준(테이커 0.055%)을 적용했고, 펀딩비·체결 환경은 원 데이터 거래소 기준이다.", ""]
    lines = [
        f"# 백테스트 보고서 {run_id}", "", *warn,
        f"- 기간: {start} ~ {end}, 종목: {', '.join(symbols)}",
        "- 검증: 학습 12개월 / 검증 3개월 워크포워드, 검증 구간만 이어 붙임",
        "- 순위는 DSR 기준 (수익률만 보고 고르면 우연히 맞은 파라미터를 고르게 됨)",
        "- 비용 시나리오: taker = 전부 시장가, limit = 지정가 진입(가격이 뚫고 지나가야 체결, 1봉 내 미체결 시 시장가) + 지정가 청산",
        "- 통과 기준: 검증 거래 300건 이상, 거래당 기대값 > 0, 연 샤프 1.5 이상, MDD 25% 이내, DSR 0.95 이상",
        "- 한계: 일별 수익률은 청산일 기준(보유 중 평가손익 미반영)이라 실제 MDD는 더 클 수 있음",
        "", "## 전 종목 합산", "", port.to_markdown(index=False), "",
    ]
    if decomp is not None and len(decomp):
        lines += ["## 거래당 손익 분해 (명목 대비, 최저 레버리지)", "",
                  "비용 전에 엣지가 있는데 비용에 먹히는지, 엣지 자체가 없는지 구분한다.", "",
                  decomp.to_markdown(index=False), ""]
    lines += ["## 차트", "", "![자산곡선](equity.png)", "", "![월별 수익률](monthly.png)", ""]
    return "\n".join(lines)
