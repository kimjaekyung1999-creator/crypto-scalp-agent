"""감시층: 포지션, 청산가까지 거리, 데이터 지연을 보고 이벤트를 낸다."""

from __future__ import annotations

from dataclasses import dataclass

from scalp_agent.config import RiskLimits
from scalp_agent.models import AccountState, Side
from scalp_agent.risk.sizing import liquidation_price


@dataclass
class MonitorEvent:
    kind: str  # "kill" | "call_commander" | "alert"
    symbol: str | None
    message: str


def check(acct: AccountState, prices: dict[str, float], limits: RiskLimits,
          liq_warn_frac: float = 0.05) -> list[MonitorEvent]:
    ev: list[MonitorEvent] = []
    if acct.data_latency_sec > limits.max_data_latency_sec or acct.api_error_rate_1m > limits.max_api_error_rate:
        ev.append(MonitorEvent("alert", None, "데이터 지연/API 오류: 신규 진입 차단"))
    for p in acct.positions:
        px = prices.get(p.symbol)
        if px is None:
            ev.append(MonitorEvent("alert", p.symbol, "시세 없음"))
            continue
        if p.stop_price is None:
            ev.append(MonitorEvent("kill", p.symbol, "서버 손절 없는 포지션 발견"))
        if p.margin_mode != "isolated":
            ev.append(MonitorEvent("alert", p.symbol, "격리 모드가 아닌 포지션"))
        liq = liquidation_price(p.entry_price, p.leverage, p.side == Side.LONG, limits.maintenance_margin_rate)
        dist = abs(px - liq) / px
        if dist < liq_warn_frac:
            ev.append(MonitorEvent("kill", p.symbol, f"청산가까지 {dist:.1%}"))
    if acct.cumulative_pnl_pct <= limits.cumulative_loss_limit_pct:
        ev.append(MonitorEvent("kill", None, "누적 손실 한도 도달: 전면 중단"))
    elif acct.pnl_month_pct <= limits.monthly_loss_limit_pct:
        ev.append(MonitorEvent("kill", None, "월간 손실 한도 도달: 전면 중단"))
    return ev
