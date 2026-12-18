"""백테스트 통계 레지스트리.

총괄이 매매안에 적는 '예상 수익률'은 반드시 여기서 나온다 (LLM 추측 금지).
워크포워드 통과 기준(B등급 이상)을 넘긴 전략만 실전에 쓸 수 있다.
"""

from __future__ import annotations

import json
from pathlib import Path

from scalp_agent.config import RESULTS_DIR
from scalp_agent.models import ExpectedReturn


class BacktestRegistry:
    def __init__(self, entries: dict[str, dict]):
        self.entries = entries

    @classmethod
    def latest(cls, results_dir: Path | None = None, data_source: str = "bybit") -> BacktestRegistry:
        """가장 최근 Bybit 데이터 결과. 대리 데이터(예: Binance) 결과는 실전에 쓰지 않는다."""
        root = results_dir or RESULTS_DIR
        for f in sorted(root.glob("*/registry.json"), reverse=True):
            entries = json.loads(f.read_text())
            if entries and all(e.get("data_source") == data_source for e in entries.values()):
                return cls(entries)
        return cls({})

    def get(self, strategy: str, leverage: float, scenario: str = "taker") -> dict | None:
        """요청 레버리지 이상에서 검증된 통계 중 가장 가까운 것 (보수적)."""
        cands = [e for e in self.entries.values()
                 if e["strategy"] == strategy and e["scenario"] == scenario and e["leverage"] >= leverage]
        return min(cands, key=lambda e: e["leverage"]) if cands else None

    def passed_strategies(self, scenario: str = "taker") -> list[str]:
        return sorted({e["strategy"] for e in self.entries.values() if e["passed"] and e["scenario"] == scenario})

    def expected(self, strategy: str, leverage: float, scenario: str = "taker") -> ExpectedReturn | None:
        e = self.get(strategy, leverage, scenario)
        if not e or not e["passed"]:
            return None
        return ExpectedReturn(
            backtest_id=e["backtest_id"], mean_pct=e["mean_pct"], low_pct=e["low_pct"],
            high_pct=e["high_pct"], win_rate=e["win_rate"], holding_hours_min=e["holding_hours_min"],
            holding_hours_max=e["holding_hours_max"], trades=e["trades"])
