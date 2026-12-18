"""사람 승인 게이트. 운영 초기(테스트넷·소액 실전 첫 2주)에는 모든 매매안을 사람이 승인한다.

TelegramApproval 은 0~2단계에서 구현 예정 (api.telegram.org 접근 필요).
"""

from __future__ import annotations

from typing import Protocol

from scalp_agent.models import RiskDecision, TradePlan


class ApprovalGateway(Protocol):
    def request(self, plan: TradePlan, decision: RiskDecision) -> bool: ...


def format_plan(plan: TradePlan, d: RiskDecision) -> str:
    e = plan.expected
    entries = " / ".join(f"{x.offset_pct:+.2f}% ({x.weight:.0%})" for x in plan.entries)
    tps = " / ".join(("추적 " + f"{t.trailing_pct}%" if t.trailing else f"{t.offset_pct:+.2f}%") + f" ({t.weight:.0%})"
                     for t in plan.take_profits)
    return (
        f"[매매안 {plan.id}] {plan.symbol} {plan.side.value.upper()} {plan.leverage:g}x 격리\n"
        f"근거: {plan.strategy} | {plan.rationale}\n"
        f"기준가 {plan.reference_price:.6g} | 진입 {entries}\n"
        f"손절 {plan.stop_offset_pct:+.2f}% | 익절 {tps}\n"
        f"포지션 {d.notional:,.0f} USDT, 손절 시 손실 {d.risk_amount:,.2f} USDT, 청산가 {d.liq_price:.6g}\n"
        + (f"백테스트 기대 {e.mean_pct:+.2f}% (범위 {e.low_pct:+.1f}~{e.high_pct:+.1f}%, 승률 {e.win_rate:.0%}, n={e.trades})\n" if e else "")
        + f"대응: {'; '.join(plan.contingency)}\n만료: {plan.expires_at:%H:%M} UTC"
        + (f"\n경고: {'; '.join(d.warnings)}" if d.warnings else "")
    )


class ConsoleApproval:
    def request(self, plan: TradePlan, decision: RiskDecision) -> bool:
        print(format_plan(plan, decision))
        return input("승인? [y/N] ").strip().lower() == "y"


class AutoReject:
    """드라이런: 매매안을 보여주기만 하고 실행하지 않는다."""

    def __init__(self):
        self.seen: list[str] = []

    def request(self, plan: TradePlan, decision: RiskDecision) -> bool:
        self.seen.append(format_plan(plan, decision))
        return False
