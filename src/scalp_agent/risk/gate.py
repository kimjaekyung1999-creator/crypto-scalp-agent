"""리스크 게이트 (통제층).

코드로 정한 한도를 넘는 매매안은 무조건 거부한다. 총괄 책임자(LLM)도 한도를 바꿀 수 없다.
판정은 순수 함수로 구현해 테스트 가능하게 둔다.
"""

from __future__ import annotations

from datetime import datetime

from scalp_agent.config import RiskLimits
from scalp_agent.models import (
    AccountState,
    MarketSnapshot,
    RiskDecision,
    Side,
    TradePlan,
    utcnow,
)
from scalp_agent.risk.sizing import (
    liquidation_distance_frac,
    liquidation_price,
    position_notional,
)

MIN_NOTIONAL_USDT = 5.0


class RiskGate:
    def __init__(self, limits: RiskLimits):
        self.limits = limits

    # ------------------------------------------------------------------ halts
    def halt_state(self, acct: AccountState) -> str | None:
        L = self.limits
        if acct.cumulative_pnl_pct <= L.cumulative_loss_limit_pct:
            return "cumulative"
        if acct.pnl_month_pct <= L.monthly_loss_limit_pct:
            return "monthly"
        if acct.pnl_week_pct <= L.weekly_loss_limit_pct and not acct.weekly_halt_acknowledged:
            return "weekly"
        if acct.pnl_today_pct <= L.daily_loss_limit_pct:
            return "daily"
        return None

    # ------------------------------------------------------------------ main
    def evaluate(
        self,
        plan: TradePlan,
        acct: AccountState,
        market: MarketSnapshot,
        now: datetime | None = None,
    ) -> RiskDecision:
        L = self.limits
        now = now or utcnow()
        reasons: list[str] = []
        warnings: list[str] = []
        d = RiskDecision(plan_id=plan.id, approved=False)

        # 0. 계좌 단위 정지
        halt = self.halt_state(acct)
        if halt:
            d.halt = halt
            reasons.append(f"손실 한도 도달로 매매 정지 ({halt})")

        # 1. 데이터·API 건강 상태
        if acct.data_latency_sec > L.max_data_latency_sec:
            reasons.append(f"데이터 지연 {acct.data_latency_sec:.1f}s > {L.max_data_latency_sec}s")
        if acct.api_error_rate_1m > L.max_api_error_rate:
            reasons.append(f"API 오류율 {acct.api_error_rate_1m:.1%} > {L.max_api_error_rate:.0%}")

        # 2. 매매안 자체 검사
        if plan.expires_at <= now:
            reasons.append("매매안 유효 시간 만료")
        if plan.symbol != market.symbol:
            reasons.append("시세 스냅샷 종목 불일치")
        if plan.margin_mode != L.margin_mode:
            reasons.append(f"증거금 모드 {plan.margin_mode} 거부 (허용: {L.margin_mode})")
        if plan.leverage > L.max_effective_leverage:
            reasons.append(f"레버리지 {plan.leverage}x > 한도 {L.max_effective_leverage}x")
        if L.require_server_stop and plan.stop_offset_pct is None:
            reasons.append("손절 없는 주문 거부")

        # 3. 전략 정지 상태 (연속 손실)
        paused = acct.strategy_paused_until.get(plan.strategy)
        if paused and paused > now:
            reasons.append(f"전략 {plan.strategy} 정지 중 (~{paused.isoformat()})")
        if acct.consecutive_losses.get(plan.strategy, 0) >= L.max_consecutive_losses:
            reasons.append(f"전략 {plan.strategy} 연속 손실 {L.max_consecutive_losses}회 도달")

        # 4. 백테스트 근거
        exp = plan.expected
        if exp is None:
            reasons.append("백테스트 통계가 없는 셋업은 실전에 쓰지 않는다")
        elif exp.mean_pct <= 0:
            reasons.append(f"백테스트 기대값 {exp.mean_pct:.3f}% <= 0")

        # 5. 포지션 크기 (손절폭 기준)
        stop_frac = plan.stop_distance_frac
        fee = acct.taker_fee
        risk_pct = min(plan.risk_pct or L.target_risk_per_trade_pct, L.max_risk_per_trade_pct)
        notional = position_notional(acct.equity, risk_pct, stop_frac, fee, market.slippage)

        # 6. 실효 레버리지 여유분
        open_notional = sum(p.notional for p in acct.positions)
        headroom = acct.equity * L.max_effective_leverage - open_notional
        if headroom < MIN_NOTIONAL_USDT:
            reasons.append("실효 레버리지 한도 소진")
        elif notional > headroom:
            warnings.append(f"실효 레버리지 한도로 포지션 축소 {notional:,.0f} -> {headroom:,.0f}")
            notional = headroom

        # 7. 동시 포지션 수
        if len(acct.positions) >= L.max_concurrent_positions:
            reasons.append(f"동시 포지션 {len(acct.positions)}개 >= {L.max_concurrent_positions}")

        # 8. 상관 그룹 합산 리스크
        group = L.group_of(plan.symbol)
        same_dir_risk = sum(
            p.risk_amount
            for p in acct.positions
            if p.side == plan.side and L.group_of(p.symbol) == group
        )
        risk_amount = notional * (stop_frac + 2 * fee + 2 * market.slippage)
        corr_cap = acct.equity * L.max_correlated_risk_pct / 100
        if same_dir_risk + risk_amount > corr_cap + 1e-9:
            allowed = corr_cap - same_dir_risk
            if allowed <= 0:
                reasons.append(f"상관 그룹 {group} {plan.side} 합산 리스크 한도 초과")
            else:
                scale = allowed / risk_amount
                warnings.append(f"상관 그룹 합산 한도로 포지션 {scale:.0%}로 축소")
                notional *= scale
                risk_amount = allowed

        # 9. 청산가 거리
        is_long = plan.side == Side.LONG
        mmr = L.maintenance_margin_rate
        liq_frac = liquidation_distance_frac(plan.leverage, mmr)
        if liq_frac < L.min_liq_to_stop_ratio * stop_frac:
            reasons.append(
                f"청산가 거리 {liq_frac:.2%} < 손절폭 {stop_frac:.2%} x {L.min_liq_to_stop_ratio}"
            )
        d.liq_price = liquidation_price(plan.avg_entry_price, plan.leverage, is_long, mmr)

        # 10. 펀딩비
        if exp is not None and exp.mean_pct > 0:
            pays = (market.funding_rate_8h > 0) == is_long and market.funding_rate_8h != 0
            if pays:
                funding_cost_pct = abs(market.funding_rate_8h) * 100 * exp.holding_hours_max / 8
                ratio = funding_cost_pct / exp.mean_pct
                if ratio > L.max_funding_to_expected_ratio:
                    reasons.append(f"예상 펀딩비가 기대수익의 {ratio:.0%} (> {L.max_funding_to_expected_ratio:.0%})")

        if notional < MIN_NOTIONAL_USDT and not reasons:
            reasons.append("포지션 크기가 최소 주문 금액보다 작다")

        # 11. 사람 승인 필요 여부
        ha = L.human_approval
        max_risk = acct.equity * L.max_risk_per_trade_pct / 100
        d.requires_human_approval = (
            ha.always
            or plan.leverage > ha.leverage_above
            or risk_amount >= ha.risk_near_limit_ratio * max_risk
        )

        d.reasons = reasons
        d.warnings = warnings
        d.approved = not reasons
        if d.approved:
            d.notional = round(notional, 2)
            d.qty = notional / plan.avg_entry_price
            d.risk_amount = round(risk_amount, 2)
        return d
