"""메모리 내 모의 거래소. 테스트와 드라이런용 (Bybit 테스트넷 연결 전 단계)."""

from __future__ import annotations

import itertools

from scalp_agent.exchange.base import Instrument, OpenOrder, OrderRequest, OrderResult
from scalp_agent.models import Position, Side


class PaperExchange:
    name = "paper"

    def __init__(self, equity: float = 3500.0, taker: float = 0.00055, maker: float = 0.0002):
        self._equity = equity
        self._fees = (maker, taker)
        self._orders: dict[str, OpenOrder] = {}
        self._positions: dict[str, Position] = {}
        self._leverage: dict[str, float] = {}
        self._isolated: set[str] = set()
        self._ids = itertools.count(1)
        self.log: list[tuple] = []
        self.instruments: dict[str, Instrument] = {}

    # --- 조회
    def equity_usdt(self) -> float:
        return self._equity

    def positions(self) -> list[Position]:
        return list(self._positions.values())

    def open_orders(self, symbol: str | None = None) -> list[OpenOrder]:
        return [o for o in self._orders.values() if symbol is None or o.symbol == symbol]

    def instrument(self, symbol: str, category: str = "linear") -> Instrument:
        return self.instruments.get(symbol, Instrument(symbol, tick_size=0.01, qty_step=0.001, min_qty=0.001))

    def fee_rates(self, symbol: str, category: str = "linear") -> tuple[float, float]:
        return self._fees

    # --- 설정
    def set_leverage(self, symbol: str, leverage: float) -> None:
        self._leverage[symbol] = leverage
        self.log.append(("leverage", symbol, leverage))

    def ensure_isolated(self, symbol: str) -> None:
        self._isolated.add(symbol)
        self.log.append(("isolated", symbol))

    # --- 주문
    def place_order(self, req: OrderRequest) -> OrderResult:
        if req.symbol not in self._isolated and not req.reduce_only:
            return OrderResult(False, error="격리 모드 미설정")
        oid = f"P{next(self._ids)}"
        self._orders[oid] = OpenOrder(oid, req.symbol, req.side, req.price, req.qty, req.reduce_only,
                                      req.client_id, {"stop_loss": req.stop_loss, "tag": req.tag})
        self.log.append(("place", oid, req))
        return OrderResult(True, oid, req.client_id)

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        ok = self._orders.pop(order_id, None) is not None
        self.log.append(("cancel", order_id, ok))
        return ok

    def cancel_all(self, symbol: str | None = None) -> int:
        ids = [k for k, o in self._orders.items() if symbol is None or o.symbol == symbol]
        for k in ids:
            del self._orders[k]
        self.log.append(("cancel_all", symbol, len(ids)))
        return len(ids)

    def close_position_market(self, symbol: str) -> OrderResult:
        pos = self._positions.pop(symbol, None)
        self.log.append(("close_market", symbol, pos is not None))
        return OrderResult(True if pos else False, error="" if pos else "포지션 없음")

    def set_trailing_stop(self, symbol: str, distance: float) -> bool:
        self.log.append(("trailing", symbol, distance))
        return symbol in self._positions

    # --- 시뮬레이션 도우미
    def fill(self, order_id: str, price: float | None = None) -> None:
        o = self._orders.pop(order_id)
        px = price or o.price
        side = Side.LONG if o.side == "Buy" else Side.SHORT
        cur = self._positions.get(o.symbol)
        if o.reduce_only and cur:
            cur.notional = max(cur.notional - o.qty * px, 0)
            if cur.notional == 0:
                del self._positions[o.symbol]
            return
        if cur:
            total = cur.notional + o.qty * px
            cur.entry_price = (cur.entry_price * cur.notional + px * o.qty * px) / total
            cur.notional = total
        else:
            self._positions[o.symbol] = Position(
                symbol=o.symbol, side=side, notional=o.qty * px, entry_price=px,
                stop_price=o.extra.get("stop_loss"), leverage=self._leverage.get(o.symbol, 1),
                strategy=o.extra.get("tag"))
