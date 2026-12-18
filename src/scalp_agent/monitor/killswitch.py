"""킬스위치: 감시층 자동 판단, 텔레그램 명령, 대시보드 버튼 세 곳에서 누를 수 있다.

작동하면 미체결 주문을 모두 취소하고, 설정에 따라 보유 포지션을 시장가로 정리한다.
상태 파일을 남겨 재시작해도 사람이 해제하기 전까지 신규 진입을 막는다.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from scalp_agent.config import DATA_DIR
from scalp_agent.exchange.base import ExchangeClient

log = logging.getLogger(__name__)


class KillSwitch:
    def __init__(self, exchange: ExchangeClient, close_positions: bool = True,
                 state_file: Path | None = None):
        self.ex = exchange
        self.close_positions = close_positions
        self.state_file = state_file or DATA_DIR / "killswitch.json"

    @property
    def engaged(self) -> bool:
        if not self.state_file.exists():
            return False
        return json.loads(self.state_file.read_text()).get("engaged", False)

    def trigger(self, reason: str, source: str = "monitor") -> dict:
        log.critical("킬스위치 작동 (%s): %s", source, reason)
        cancelled = self.ex.cancel_all()
        closed = []
        if self.close_positions:
            for p in self.ex.positions():
                res = self.ex.close_position_market(p.symbol)
                closed.append({"symbol": p.symbol, "ok": res.ok, "error": res.error})
        state = {"engaged": True, "reason": reason, "source": source,
                 "at": datetime.now(UTC).isoformat(), "cancelled": cancelled, "closed": closed}
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        return state

    def release(self, operator: str) -> None:
        """사람만 해제한다."""
        if self.state_file.exists():
            state = json.loads(self.state_file.read_text())
            state.update(engaged=False, released_by=operator, released_at=datetime.now(UTC).isoformat())
            self.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2))
