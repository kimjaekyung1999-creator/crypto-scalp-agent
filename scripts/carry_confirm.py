"""funding_carry 확인 검증 (2026-12-18 사전 고정).

엣지 탐색에서 쓴 10개 종목과 겹치지 않는 후보 20개로, 파라미터를 다시 고르지 않고 검증한다.
- 고정 파라미터: 탐색 워크포워드 최빈 선택값 days=3, k=3, rebalance=7
- 비교: 같은 20개에서 워크포워드 재실행, 30개 전체(참고용)
- 민감도: 가중치 1~2일 추가 지연, 비용 2배
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scalp_agent.backtest.portfolio import (
    asset_returns,
    build_panel,
    portfolio_pnl,
    walk_forward_weights,
)
from scalp_agent.backtest.portfolio_strategies import STRATEGIES
from scalp_agent.backtest.stats import max_drawdown, sharpe
from scalp_agent.config import RESULTS_DIR, load_fees
from scalp_agent.data.binance_vision import ALT_CANDIDATES
from scalp_agent.data.store import ParquetStore, load_bars

START, END = "2024-01-01", "2026-11-30"
FIXED = {"days": 3, "k": 3, "rebalance": 7}


def stats(n: pd.Series) -> dict:
    eq = (1 + n).cumprod()
    return {"연 수익(순)": round(float(n.mean() * 365), 3), "연 샤프": round(sharpe(n), 2),
            "최대 낙폭": round(float(max_drawdown(eq)), 3),
            **{f"{y}년": round(float(g.sum()), 3) for y, g in n.groupby(n.index.year)}}


def main():
    store = ParquetStore(exchange="binance")
    meta = json.loads((store.root / "backtest_universe.json").read_text())
    used = meta["core"] + meta["alts"]
    fresh = [s for s in ALT_CANDIDATES if s not in used]
    fees = load_fees()
    strat = next(s for s in STRATEGIES if s.name == "funding_carry")
    rows = []
    for label, syms in (("새 종목 20개", fresh), ("전체 30개(참고)", used + fresh)):
        bars = {s: load_bars(store, s, "60").loc[START:END] for s in syms}
        bars = {s: b for s, b in bars.items() if len(b)}
        panel = build_panel(bars)
        cost = fees.linear["taker"] + float(np.mean([fees.slip(s) for s in bars]))
        ar = asset_returns(panel, strat.asset)
        for lag, cm, tag in ((0, 1, "고정 파라미터"), (1, 1, "+1일 지연"), (2, 1, "+2일 지연"), (0, 2, "비용 2배")):
            pnl = portfolio_pnl(strat.weights(panel, FIXED).shift(lag), ar, cost * cm)
            rows.append({"종목군": label, "조건": tag, "기간": "2024-01~2026-11", **stats(pnl["net"].loc[START:END])})
        wf = walk_forward_weights(strat, panel, cost, 0.0, START, END)
        rows.append({"종목군": label, "조건": "워크포워드 재실행", "기간": "2025-01~2026-11",
                     **stats(wf.oos["net"]), "DSR": wf.row["DSR"], "판정": wf.row["판정"]})
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "carry_confirm_binance"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
