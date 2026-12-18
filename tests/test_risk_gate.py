from datetime import timedelta

import pytest
from pydantic import ValidationError

from scalp_agent.models import EntryLeg, Position, Side, utcnow
from scalp_agent.risk import RiskGate, liquidation_price, position_notional


def test_position_size_from_stop_not_leverage():
    # 기획안 예시: 1회 손실 5만 원, 손절폭 2% -> 포지션 250만 원
    assert position_notional(5_000_000, 1.0, 0.02) == pytest.approx(2_500_000)


def test_liquidation_price_isolated():
    assert liquidation_price(100, 3, True, 0.005) == pytest.approx(100 * (1 - 1 / 3 + 0.005))
    assert liquidation_price(100, 3, False, 0.005) == pytest.approx(100 * (1 + 1 / 3 - 0.005))


def test_example_plan_approved(limits, plan, acct, market):
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert d.approved, d.reasons
    # 손절 시 손실은 계좌 1% 이내
    assert d.risk_amount <= acct.equity * 0.01 + 1e-6
    assert d.notional <= acct.equity * limits.max_effective_leverage


def test_rejects_cross_margin(limits, plan, acct, market):
    plan.margin_mode = "cross"
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert not d.approved and any("증거금 모드" in r for r in d.reasons)


def test_rejects_leverage_above_limit(limits, plan, acct, market):
    plan.leverage = 5
    assert not RiskGate(limits).evaluate(plan, acct, market).approved


def test_rejects_liq_too_close(limits, plan, acct, market):
    # 3배 -> 청산 거리 32.8%. 손절폭이 크면(>16%) 거부되어야 함
    plan.stop_offset_pct = -20
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert any("청산가 거리" in r for r in d.reasons)


def test_rejects_without_backtest(limits, plan, acct, market):
    plan.expected = None
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert not d.approved


@pytest.mark.parametrize("field,value,halt", [
    ("pnl_today_pct", -3.0, "daily"),
    ("pnl_week_pct", -8.5, "weekly"),
    ("pnl_month_pct", -15.0, "monthly"),
])
def test_loss_limit_halts(limits, plan, acct, market, field, value, halt):
    setattr(acct, field, value)
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert not d.approved and d.halt == halt


def test_cumulative_halt(limits, plan, acct, market):
    acct.equity = acct.initial_equity * 0.69
    assert RiskGate(limits).evaluate(plan, acct, market).halt == "cumulative"


def test_data_latency_blocks(limits, plan, acct, market):
    acct.data_latency_sec = 2.5
    assert not RiskGate(limits).evaluate(plan, acct, market).approved


def test_consecutive_losses_pause(limits, plan, acct, market):
    acct.consecutive_losses[plan.strategy] = 4
    assert not RiskGate(limits).evaluate(plan, acct, market).approved
    acct.consecutive_losses[plan.strategy] = 0
    acct.strategy_paused_until[plan.strategy] = utcnow() + timedelta(hours=3)
    assert not RiskGate(limits).evaluate(plan, acct, market).approved


def test_max_concurrent_positions(limits, plan, acct, market):
    acct.positions = [
        Position(symbol=s, side=Side.SHORT, notional=10, entry_price=1, stop_price=1.01, leverage=1)
        for s in ("BTCUSDT", "SOLUSDT", "XRPUSDT")
    ]
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert any("동시 포지션" in r for r in d.reasons)


def test_correlated_exposure_shrinks_or_rejects(limits, plan, acct, market):
    # 이미 같은 방향 롱에서 계좌 2% 위험을 쓰고 있으면 거부
    acct.positions = [Position(symbol="BTCUSDT", side=Side.LONG, notional=3500,
                               entry_price=100, stop_price=98, leverage=1)]
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert any("상관 그룹" in r for r in d.reasons)
    # 1.5% 위험이면 축소해서 승인
    acct.positions[0].stop_price = 98.5
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert d.approved and d.warnings
    assert d.risk_amount == pytest.approx(acct.equity * 0.005, rel=1e-3)


def test_funding_too_expensive(limits, plan, acct, market):
    market.funding_rate_8h = 0.001  # 0.1%/8h * 24h = 0.3% > 0.6% * 30%
    d = RiskGate(limits).evaluate(plan, acct, market)
    assert any("펀딩비" in r for r in d.reasons)
    # 숏이 받는 쪽이면 문제 없음 -> 롱 펀딩이 음수일 때 승인
    market.funding_rate_8h = -0.001
    assert RiskGate(limits).evaluate(plan, acct, market).approved


def test_human_approval_conditions(plan, acct, market):
    from scalp_agent.config import RiskLimits
    gate = RiskGate(RiskLimits())  # always=True 기본값
    assert gate.evaluate(plan, acct, market).requires_human_approval


def test_expired_plan(limits, plan, acct, market):
    plan.expires_at = utcnow() - timedelta(seconds=1)
    assert not RiskGate(limits).evaluate(plan, acct, market).approved


def test_plan_validation_rejects_bad_geometry(plan):
    data = plan.model_dump()
    data["stop_offset_pct"] = -1.0  # 3차 진입(-1.5)보다 위
    with pytest.raises(ValidationError):
        type(plan)(**data)
    data = plan.model_dump()
    data["entries"] = [EntryLeg(offset_pct=0.5, weight=1.0).model_dump()]  # 롱인데 위에서 진입
    with pytest.raises(ValidationError):
        type(plan)(**data)


def test_risk_pct_capped_and_near_limit_needs_human(limits, plan, acct, market):
    gate = RiskGate(limits)
    d = gate.evaluate(plan, acct, market)
    assert d.risk_amount == pytest.approx(acct.equity * 0.0075, rel=1e-3) and not d.requires_human_approval
    plan.risk_pct = 5.0  # 한도(1%)로 잘림 + 한도 근접 -> 사람 승인
    d = gate.evaluate(plan, acct, market)
    assert d.risk_amount == pytest.approx(acct.equity * 0.01, rel=1e-3) and d.requires_human_approval
