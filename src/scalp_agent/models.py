"""에이전트 간 표준 양식: 하위 에이전트 보고서, 총괄 매매안, 리스크 판정.

양식이 고정돼야 리스크 게이트가 자동으로 검사하고, 나중에 실제 결과와 비교할 수 있다.
가격은 모두 '기준가 대비 %'로 적는다 (롱: 진입은 음수, 익절은 양수 / 숏은 반대).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


class Side(StrEnum):
    LONG = "long"
    SHORT = "short"


class Stance(StrEnum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"
    INFO = "info"


class EvidenceKind(StrEnum):
    """서로 다른 근거 종류. 매매안은 서로 다른 종류 2개 이상이 같은 방향일 때만 만든다."""

    MARKET_DATA = "market_data"
    DERIVATIVES = "derivatives"
    CHART = "chart"
    NEWS = "news"
    OPEN_SOURCE = "open_source"
    ACADEMIC = "academic"
    BACKTEST = "backtest"


class AgentReport(BaseModel):
    """하위 에이전트 보고서 항목: 작성자·시각, 결론, 근거 데이터, 확신도, 유효 시간, 반대 시나리오."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    author: str
    kind: EvidenceKind
    created_at: datetime = Field(default_factory=utcnow)
    symbol: str | None = None
    stance: Stance
    summary: str
    evidence: dict[str, float | str | bool | None] = Field(default_factory=dict)
    strategy: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    valid_until: datetime
    counter_scenario: str = ""

    def is_valid(self, now: datetime | None = None) -> bool:
        return (now or utcnow()) <= self.valid_until


class EntryLeg(BaseModel):
    offset_pct: float = Field(description="기준가 대비 진입가 %. 롱이면 0 이하, 숏이면 0 이상")
    weight: float = Field(gt=0, le=1)


class TakeProfitLeg(BaseModel):
    offset_pct: float | None = Field(
        default=None, description="기준가 대비 익절가 %. trailing=true면 null"
    )
    weight: float = Field(gt=0, le=1)
    trailing: bool = False
    trailing_pct: float | None = Field(default=None, description="추적 손절 폭 %")


class ExpectedReturn(BaseModel):
    """백테스트 통계에서 구한 값만 허용 (LLM 추측 금지). 코드가 백테스트 레지스트리에서 채운다."""

    backtest_id: str
    mean_pct: float
    low_pct: float
    high_pct: float
    win_rate: float = Field(ge=0, le=1)
    holding_hours_min: float
    holding_hours_max: float
    trades: int


class TradePlan(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime
    symbol: str
    category: str = "linear"
    side: Side
    strategy: str
    report_ids: list[str] = Field(min_length=1)
    rationale: str
    reference_price: float = Field(gt=0)
    entries: list[EntryLeg] = Field(min_length=1, max_length=3)
    stop_offset_pct: float = Field(description="손절가(무효화 지점), 기준가 대비 %")
    take_profits: list[TakeProfitLeg] = Field(min_length=1, max_length=3)
    leverage: float = Field(gt=0, le=10)
    margin_mode: str = "isolated"
    contingency: list[str] = Field(default_factory=list)
    max_holding_hours: float = Field(gt=0)
    expected: ExpectedReturn | None = None
    confidence: float = Field(ge=0, le=1)
    risk_pct: float | None = Field(
        default=None, gt=0, description="1회 손실 목표 (계좌 대비 %). None = 기본값. 한도를 넘으면 한도로 잘린다"
    )

    @field_validator("entries", "take_profits")
    @classmethod
    def _weights_sum_to_one(cls, legs):
        total = sum(leg.weight for leg in legs)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"비중 합이 1이어야 한다 (현재 {total:.4f})")
        return legs

    @model_validator(mode="after")
    def _direction_consistent(self):
        sign = 1 if self.side == Side.LONG else -1
        for leg in self.entries:
            if sign * leg.offset_pct > 1e-9:
                raise ValueError("진입가가 기준가보다 불리한 쪽에 있다 (지정가 원칙 위반)")
        worst_entry = min(sign * e.offset_pct for e in self.entries)
        if sign * self.stop_offset_pct >= worst_entry:
            raise ValueError("손절가가 진입가보다 유리한 쪽에 있다")
        for tp in self.take_profits:
            if tp.trailing:
                if not tp.trailing_pct or tp.trailing_pct <= 0:
                    raise ValueError("추적 손절에는 trailing_pct가 필요하다")
            elif tp.offset_pct is None or sign * tp.offset_pct <= 0:
                raise ValueError("익절가는 기준가보다 유리한 쪽이어야 한다")
        return self

    # --- 가격 계산 도우미 ---
    def price_at(self, offset_pct: float) -> float:
        return self.reference_price * (1 + offset_pct / 100)

    @property
    def avg_entry_offset_pct(self) -> float:
        return sum(e.offset_pct * e.weight for e in self.entries)

    @property
    def avg_entry_price(self) -> float:
        return self.price_at(self.avg_entry_offset_pct)

    @property
    def stop_price(self) -> float:
        return self.price_at(self.stop_offset_pct)

    @property
    def stop_distance_frac(self) -> float:
        """가중 평균 진입가에서 손절가까지 거리 (비율)."""
        return abs(self.avg_entry_price - self.stop_price) / self.avg_entry_price


class Position(BaseModel):
    symbol: str
    side: Side
    notional: float = Field(ge=0, description="USDT 기준 포지션 금액")
    entry_price: float
    stop_price: float | None
    leverage: float
    margin_mode: str = "isolated"
    strategy: str | None = None

    @property
    def risk_amount(self) -> float:
        if self.stop_price is None:
            return self.notional  # 손절 없는 포지션은 전액 위험으로 본다
        return self.notional * abs(self.entry_price - self.stop_price) / self.entry_price


class AccountState(BaseModel):
    equity: float = Field(gt=0, description="USDT 환산 자본")
    peak_equity: float = Field(gt=0)
    initial_equity: float = Field(gt=0)
    positions: list[Position] = Field(default_factory=list)
    pnl_today_pct: float = 0.0
    pnl_week_pct: float = 0.0
    pnl_month_pct: float = 0.0
    consecutive_losses: dict[str, int] = Field(default_factory=dict)
    strategy_paused_until: dict[str, datetime] = Field(default_factory=dict)
    weekly_halt_acknowledged: bool = False
    data_latency_sec: float = 0.0
    api_error_rate_1m: float = 0.0
    taker_fee: float = 0.00055
    maker_fee: float = 0.0002

    @property
    def cumulative_pnl_pct(self) -> float:
        return (self.equity / self.initial_equity - 1) * 100


class MarketSnapshot(BaseModel):
    symbol: str
    last_price: float
    funding_rate_8h: float = 0.0  # 8시간 환산 비율 (0.0001 = 0.01%)
    slippage: float = 0.0005
    timestamp: datetime = Field(default_factory=utcnow)


class RiskDecision(BaseModel):
    plan_id: str
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notional: float = 0.0
    qty: float = 0.0
    risk_amount: float = 0.0
    liq_price: float | None = None
    requires_human_approval: bool = True
    halt: str | None = None  # "daily" | "weekly" | "monthly" | "cumulative"
