"""2차 엣지 탐색: 큰 한 방 / 적은 거래 / 펀딩비 후보 (2026-12-18 사전 등록).

절차 (실행 전에 고정):
1. 탐색용 10개 종목에서 워크포워드 (12개월 학습 -> 3개월 검증, 1배, 테이커 비용)
2. 확인 검증: 탐색에 안 쓴 20개 종목에, 1단계에서 가장 자주 고른 파라미터를 그대로 적용
   (2024-01 ~ 2026-11 전체, 다시 고르지 않음). 비용 2배 민감도 포함
3. 참고: 30개 전체 워크포워드
기각 조건: 1단계 기획안 기준 미달, 또는 2단계에서 기대값 <= 0 이거나 샤프 < 0.5
DSR 은 이번 후보군 시도 수와, 지금까지 누적 시도 수(1차 125 + 엣지 탐색 270 + 이번 40) 두 가지로 보고한다.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from scalp_agent.backtest.charts import plot_equity
from scalp_agent.backtest.engine import CostModel, apply_costs
from scalp_agent.backtest.resample import resample_bars
from scalp_agent.backtest.stats import (
    deflated_sharpe,
    equity_curve,
    max_drawdown,
    sharpe,
    trade_stats,
)
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.strategies.edge2 import CANDIDATES_2
from scalp_agent.backtest.walkforward import portfolio_daily, raw_trades_for_grid, walk_forward
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.binance_vision import ALT_CANDIDATES
from scalp_agent.data.store import ParquetStore, load_bars

START, END = "2024-01-01", "2026-11-30"
PRIOR_TRIALS = sum(len(s.grid()) for s in REGISTRY.values()) + 270  # 1차 단타 + 엣지 탐색
log = logging.getLogger("edge2")


def bars_for(strategy, raw_bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if strategy.timeframe == "60":
        return raw_bars
    return {s: resample_bars(b, strategy.timeframe) for s, b in raw_bars.items()}


def fixed_eval(strategy, bars, params, cost, slip, scale=1.0):
    raw = raw_trades_for_grid(strategy, bars, grid=[params])
    t = next(iter(raw.values()))
    c = CostModel(taker=cost.taker * scale, maker=cost.maker * scale, slippage=cost.slippage * scale)
    t = apply_costs(t, c, 1, {k: v * scale for k, v in slip.items()})
    d = portfolio_daily(t, list(bars), pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC"))
    ts = trade_stats(t)
    eq = equity_curve(d)
    return {"거래 수": ts["trades"], "승률": round(ts["win_rate"], 3), "거래당 기대값(bp)": round(ts["exp_bp"], 1),
            "연 수익(순)": round(float(d.mean() * 365), 4), "연 샤프": round(sharpe(d), 2),
            "최대 낙폭": round(float(max_drawdown(np.concatenate([[1.0], eq.to_numpy()]))), 3)}, d


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = ParquetStore(exchange="binance")
    meta = json.loads((store.root / "backtest_universe.json").read_text())
    used = meta["core"] + meta["alts"]
    fresh = [s for s in ALT_CANDIDATES if s not in used]
    fees = load_fees()
    cost = CostModel(taker=fees.linear["taker"], maker=fees.linear["maker"], slippage=fees.slip("default"))
    load = lambda syms: {s: b for s in syms if len(b := load_bars(store, s, "60").loc[START:END])}  # noqa: E731
    raw_used, raw_fresh = load(used), load(fresh)
    slip = {s: fees.slip(s) for s in list(raw_used) + list(raw_fresh)}
    batch_n = sum(len(s.grid()) for s in CANDIDATES_2.values())
    total_n = PRIOR_TRIALS + batch_n

    out = RESULTS_DIR / "edge_search2_binance"
    out.mkdir(parents=True, exist_ok=True)
    wf_rows, conf_rows, curves, all_sr = [], [], {}, []
    wf_cache = {}
    for name, strat in CANDIDATES_2.items():
        bu = bars_for(strat, raw_used)
        res = walk_forward(strat, bu, 1, cost, "taker", slip)
        all_sr.append(res.trial_sharpes)
        head = dict(res.rows[0])
        wf_cache[name] = res
        params = [w["params"] for w in res.windows if w["params"]]
        keys = [json.dumps(p, sort_keys=True) for p in params]
        modal = json.loads(max(set(keys), key=keys.count)) if keys else None
        head["최빈 파라미터"] = json.dumps(modal, ensure_ascii=False)
        wf_rows.append(head)
        curves[name] = res.oos_daily
        log.info("%s WF -> %s", name, head["판정"])
        if modal is None:
            continue
        bf = bars_for(strat, raw_fresh)
        for label, scale in (("고정 파라미터", 1.0), ("비용 2배", 2.0)):
            r, _ = fixed_eval(strat, bf, modal, cost, slip, scale)
            conf_rows.append({"전략": name, "종목군": "새 종목 20개", "조건": label, **r})
        r, _ = fixed_eval(strat, bu, modal, cost, slip)
        conf_rows.append({"전략": name, "종목군": "탐색 10개", "조건": "고정 파라미터(전체 기간)", **r})
        ball = {**bu, **bf}
        res30 = walk_forward(strat, ball, 1, cost, "taker", slip)
        h30 = res30.rows[0]
        conf_rows.append({"전략": name, "종목군": "전체 30개", "조건": "워크포워드(2025-01~)",
                          "거래 수": h30["검증 거래 수"], "승률": h30["승률"], "거래당 기대값(bp)": h30["거래당 기대값(bp)"],
                          "연 수익(순)": round(float(res30.oos_daily.mean() * 365), 4), "연 샤프": h30["연 샤프"],
                          "최대 낙폭": h30["최대 낙폭(실제)"], "판정": h30["판정"]})

    all_sr = np.concatenate(all_sr)
    for row, name in zip(wf_rows, CANDIDATES_2, strict=True):
        row["DSR(누적 N)"] = round(deflated_sharpe(wf_cache[name].oos_daily.to_numpy(), total_n, all_sr), 3)
    conf = pd.DataFrame(conf_rows)
    verdict = {}
    for name in CANDIDATES_2:
        wf_ok = wf_rows[list(CANDIDATES_2).index(name)]["판정"].startswith("통과")
        c = conf[(conf["전략"] == name) & (conf["종목군"] == "새 종목 20개") & (conf["조건"] == "고정 파라미터")]
        c_ok = len(c) and c["거래당 기대값(bp)"].iloc[0] > 0 and c["연 샤프"].iloc[0] >= 0.5
        verdict[name] = "통과" if wf_ok and c_ok else ("확인 검증만 통과(1단계 미달)" if c_ok else "탈락")
    wf = pd.DataFrame(wf_rows)
    wf["최종"] = wf["전략"].map(verdict)
    cols = ["전략", "최빈 파라미터", "검증 거래 수", "승률", "손익비", "거래당 기대값(bp)", "월평균 수익률", "연 샤프",
            "DSR", "DSR(누적 N)", "최대 낙폭(실제)", "판정", "최종"]
    wf = wf[cols]
    wf.to_csv(out / "walkforward.csv", index=False, encoding="utf-8-sig")
    conf.to_csv(out / "confirm.csv", index=False, encoding="utf-8-sig")
    plot_equity({"검증 구간 (1배, 테이커 비용, 탐색 10개 종목)": curves}, out / "equity.png",
                "2차 엣지 탐색 후보 워크포워드 자산곡선 [binance 데이터]")
    md = ["# 2차 엣지 탐색 결과 (binance 데이터)", "",
          f"- 이번 시도 수 {batch_n}, 누적 시도 수 {total_n}", "", "## 1단계: 워크포워드 (탐색 10개 종목, 2025-01~2026-11)", "",
          wf.to_markdown(index=False), "", "## 2단계: 확인 검증", "", conf.to_markdown(index=False), "",
          "![자산곡선](equity.png)", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
