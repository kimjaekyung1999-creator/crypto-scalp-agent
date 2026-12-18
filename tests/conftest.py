from datetime import timedelta

import pytest

from scalp_agent.config import RiskLimits
from scalp_agent.models import (
    AccountState,
    EntryLeg,
    ExpectedReturn,
    MarketSnapshot,
    Side,
    TakeProfitLeg,
    TradePlan,
    utcnow,
)


@pytest.fixture
def limits():
    return RiskLimits(human_approval={"always": False})


@pytest.fixture
def expected():
    return ExpectedReturn(
        backtest_id="bt1", mean_pct=0.6, low_pct=-2.5, high_pct=3.0, win_rate=0.52,
        holding_hours_min=4, holding_hours_max=24, trades=400,
    )


@pytest.fixture
def plan(expected):
    # 기획안 예시: ETHUSDT 롱, -0.3/-0.8/-1.5 진입, -2.5 손절, +1.5/+3/추적 익절, 3배 격리
    return TradePlan(
        expires_at=utcnow() + timedelta(hours=1),
        symbol="ETHUSDT",
        side=Side.LONG,
        strategy="intraday_momentum",
        report_ids=["r1", "r2"],
        rationale="장중 모멘텀 + OI 증가·펀딩비 중립",
        reference_price=3000.0,
        entries=[EntryLeg(offset_pct=-0.3, weight=0.4), EntryLeg(offset_pct=-0.8, weight=0.3),
                 EntryLeg(offset_pct=-1.5, weight=0.3)],
        stop_offset_pct=-2.5,
        take_profits=[TakeProfitLeg(offset_pct=1.5, weight=0.4), TakeProfitLeg(offset_pct=3.0, weight=0.3),
                      TakeProfitLeg(trailing=True, trailing_pct=1.0, weight=0.3)],
        leverage=3,
        max_holding_hours=24,
        expected=expected,
        confidence=0.65,
    )


@pytest.fixture
def acct():
    return AccountState(equity=3500.0, peak_equity=3500.0, initial_equity=3500.0)


@pytest.fixture
def market():
    return MarketSnapshot(symbol="ETHUSDT", last_price=3000.0, funding_rate_8h=0.0001, slippage=0.0002)
