"""한 주기 실행: 하위 에이전트 -> 총괄 -> 리스크 게이트 -> (사람 승인) -> 실행 엔진.

총괄은 1~4시간마다 또는 감시층 이벤트(급변·주요 뉴스·무효화 조건) 때 호출된다.
초 단위 대응(손절, 무효화)은 거래소 서버 손절과 감시층 코드가 맡는다.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import pandas as pd

from scalp_agent.agents.approval import ApprovalGateway
from scalp_agent.agents.commander import Commander
from scalp_agent.agents.reporters import Reporter
from scalp_agent.config import DATA_DIR, RiskLimits, load_fees
from scalp_agent.exchange.base import ExchangeClient
from scalp_agent.execution.engine import ExecutionEngine, ExecutionRefused
from scalp_agent.models import AccountState, AgentReport, MarketSnapshot, utcnow
from scalp_agent.monitor.killswitch import KillSwitch
from scalp_agent.risk.gate import RiskGate

log = logging.getLogger(__name__)


class AccountTracker:
    """자본 스냅샷을 기록해 일·주·월 손익률과 연속 손실을 계산한다."""

    def __init__(self, path: Path | None = None, initial_equity: float | None = None):
        self.path = path or DATA_DIR / "account.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            "initial_equity": initial_equity, "peak_equity": initial_equity, "snapshots": [],
            "consecutive_losses": {}, "paused_until": {}, "weekly_halt_ack": False}

    def _ref(self, since: pd.Timestamp) -> float | None:
        snaps = [s for s in self.state["snapshots"] if pd.Timestamp(s["t"]) >= since]
        return snaps[0]["equity"] if snaps else None

    def record_trade_result(self, strategy: str, pnl: float, limits: RiskLimits) -> None:
        cl = self.state["consecutive_losses"]
        cl[strategy] = cl.get(strategy, 0) + 1 if pnl < 0 else 0
        if cl[strategy] >= limits.max_consecutive_losses:
            until = utcnow() + timedelta(hours=limits.consecutive_loss_pause_hours)
            self.state["paused_until"][strategy] = until.isoformat()
            cl[strategy] = 0
        self.save()

    def snapshot(self, ex: ExchangeClient, latency: float = 0.0, err_rate: float = 0.0) -> AccountState:
        eq = ex.equity_usdt()
        now = pd.Timestamp.now(tz="UTC")
        st = self.state
        st["initial_equity"] = st["initial_equity"] or eq
        st["peak_equity"] = max(st["peak_equity"] or eq, eq)
        st["snapshots"].append({"t": now.isoformat(), "equity": eq})
        st["snapshots"] = st["snapshots"][-20000:]
        self.save()

        def pct(since):
            ref = self._ref(since)
            return (eq / ref - 1) * 100 if ref else 0.0

        maker, taker = (0.0002, 0.00055)
        return AccountState(
            equity=eq, peak_equity=st["peak_equity"], initial_equity=st["initial_equity"],
            positions=ex.positions(),
            pnl_today_pct=pct(now.floor("D")),
            pnl_week_pct=pct((now - pd.Timedelta(days=now.weekday())).floor("D")),
            pnl_month_pct=pct(now.replace(day=1).floor("D")),
            consecutive_losses=st["consecutive_losses"],
            strategy_paused_until={k: pd.Timestamp(v).to_pydatetime() for k, v in st["paused_until"].items()},
            weekly_halt_acknowledged=st["weekly_halt_ack"], data_latency_sec=latency,
            api_error_rate_1m=err_rate, maker_fee=maker, taker_fee=taker,
        )

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, ensure_ascii=False))


@dataclass
class Orchestrator:
    reporters: list[Reporter]
    commander: Commander
    gate: RiskGate
    exchange: ExchangeClient
    approval: ApprovalGateway
    tracker: AccountTracker
    bars_provider: Callable[[str], pd.DataFrame]
    killswitch: KillSwitch | None = None
    engine: ExecutionEngine = field(init=False)

    def __post_init__(self):
        self.engine = ExecutionEngine(self.exchange)

    def run_cycle(self, symbols: list[str]) -> dict:
        if self.killswitch and self.killswitch.engaged:
            return {"status": "halted", "reason": "킬스위치 작동 중 (사람이 해제해야 함)"}
        fees = load_fees()
        reports: list[AgentReport] = []
        snapshots: dict[str, MarketSnapshot] = {}
        for sym in symbols:
            bars = self.bars_provider(sym)
            last_fr = bars["funding_rate"][bars["funding_rate"] != 0]
            snapshots[sym] = MarketSnapshot(
                symbol=sym, last_price=float(bars["close"].iloc[-1]),
                funding_rate_8h=float(last_fr.iloc[-1]) if len(last_fr) else 0.0, slippage=fees.slip(sym))
            for rep in self.reporters:
                try:
                    reports.extend(rep.run(sym, bars))
                except Exception as e:  # noqa: BLE001  한 에이전트 실패가 전체를 멈추지 않게
                    log.exception("%s 보고 실패 (%s): %s", rep.name, sym, e)
        acct = self.tracker.snapshot(self.exchange)
        res = self.commander.decide(reports, snapshots, acct)
        out = {"status": "no_trade", "note": res.note, "reports": len(reports)}
        if res.output:
            out["followups"] = [f.model_dump() for f in res.output.followups]
        if not res.plan:
            return out
        decision = self.gate.evaluate(res.plan, acct, snapshots[res.plan.symbol])
        out.update(plan=res.plan.model_dump(mode="json"), risk=decision.model_dump(mode="json"))
        if not decision.approved:
            out["status"] = "rejected_by_risk_gate"
            return out
        approved = True
        if decision.requires_human_approval:
            approved = self.approval.request(res.plan, decision)
        if not approved:
            out["status"] = "not_approved"
            return out
        try:
            lt = self.engine.execute(res.plan, decision, human_approved=approved)
            out.update(status="executed", orders=lt.entry_order_ids)
        except ExecutionRefused as e:
            out.update(status="execution_refused", error=str(e))
        return out
