"""거래소 추상화 계층. 필요하면 국내 신고 거래소(현물)로 교체할 수 있게 인터페이스만 의존한다."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from scalp_agent.models import Position

OrderSide = Literal["Buy", "Sell"]


@dataclass
class OrderRequest:
    symbol: str
    side: OrderSide
    qty: float
    price: float | None  # None = 시장가
    category: str = "linear"
    post_only: bool = True
    reduce_only: bool = False
    stop_loss: float | None = None  # 서버 손절 (진입 주문에 함께 등록)
    take_profit: float | None = None
    client_id: str = ""
    tag: str = ""


@dataclass
class OrderResult:
    ok: bool
    order_id: str = ""
    client_id: str = ""
    error: str = ""


@dataclass
class Instrument:
    symbol: str
    tick_size: float
    qty_step: float
    min_qty: float
    min_notional: float = 5.0


@dataclass
class OpenOrder:
    order_id: str
    symbol: str
    side: OrderSide
    price: float | None
    qty: float
    reduce_only: bool
    client_id: str = ""
    extra: dict = field(default_factory=dict)


class ExchangeClient(Protocol):
    name: str

    def equity_usdt(self) -> float: ...
    def positions(self) -> list[Position]: ...
    def open_orders(self, symbol: str | None = None) -> list[OpenOrder]: ...
    def instrument(self, symbol: str, category: str = "linear") -> Instrument: ...
    def fee_rates(self, symbol: str, category: str = "linear") -> tuple[float, float]: ...
    def set_leverage(self, symbol: str, leverage: float) -> None: ...
    def ensure_isolated(self, symbol: str) -> None: ...
    def place_order(self, req: OrderRequest) -> OrderResult: ...
    def cancel_order(self, symbol: str, order_id: str) -> bool: ...
    def cancel_all(self, symbol: str | None = None) -> int: ...
    def close_position_market(self, symbol: str) -> OrderResult: ...
    def set_trailing_stop(self, symbol: str, distance: float) -> bool: ...


def round_step(x: float, step: float) -> float:
    if step <= 0:
        return x
    return round(round(x / step) * step, 12)


def floor_step(x: float, step: float) -> float:
    if step <= 0:
        return x
    import math

    return round(math.floor(x / step + 1e-9) * step, 12)
