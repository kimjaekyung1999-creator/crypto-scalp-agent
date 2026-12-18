"""실행 엔진 (실행층). 주문 권한은 여기에만 있다.

- 리스크 게이트가 승인한 매매안만 받는다.
- 1~3차 분할 진입을 지정가(PostOnly, 메이커)로 걸고, 각 진입 주문에 서버 손절을 함께 등록한다.
  -> 봇이 멈춰도 손절은 거래소 서버에서 작동한다.
- 익절은 체결된 수량 기준 reduce-only 지정가로 건다 (on_position_update).
- 불공정거래 방지: 자기체결 방지, 취소 비율·주문 빈도 상한.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field

from scalp_agent.exchange.base import (
    ExchangeClient,
    OrderRequest,
    OrderResult,
    floor_step,
    round_step,
)
from scalp_agent.models import RiskDecision, Side, TradePlan

log = logging.getLogger(__name__)


class ExecutionRefused(RuntimeError):
    pass


@dataclass
class OrderThrottle:
    """체결 의사 없는 대량 주문·즉시 취소 반복 방지."""

    max_orders_per_min: int = 30
    max_cancel_ratio: float = 0.8  # 최근 60분 취소/신규 비율
    min_orders_for_ratio: int = 20
    _placed: deque = field(default_factory=deque)
    _cancelled: deque = field(default_factory=deque)

    def _trim(self, now: float):
        for dq, win in ((self._placed, 3600), (self._cancelled, 3600)):
            while dq and now - dq[0] > win:
                dq.popleft()

    def check_place(self, now: float | None = None) -> None:
        now = now or time.time()
        self._trim(now)
        if sum(1 for t in self._placed if now - t <= 60) >= self.max_orders_per_min:
            raise ExecutionRefused("분당 주문 수 상한")
        if len(self._placed) >= self.min_orders_for_ratio and \
                len(self._cancelled) / len(self._placed) > self.max_cancel_ratio:
            raise ExecutionRefused("취소 비율 상한 초과 (체결 의사 없는 주문 반복 방지)")

    def record_place(self, now: float | None = None):
        self._placed.append(now or time.time())

    def record_cancel(self, now: float | None = None):
        self._cancelled.append(now or time.time())


@dataclass
class LiveTrade:
    plan: TradePlan
    decision: RiskDecision
    entry_order_ids: list[str]
    tp_order_ids: list[str] = field(default_factory=list)
    tp_placed_for_qty: float = 0.0


class ExecutionEngine:
    def __init__(self, exchange: ExchangeClient, throttle: OrderThrottle | None = None):
        self.ex = exchange
        self.throttle = throttle or OrderThrottle()
        self.live: dict[str, LiveTrade] = {}

    def _place(self, req: OrderRequest) -> OrderResult:
        self.throttle.check_place()
        self._check_self_trade(req)
        res = self.ex.place_order(req)
        self.throttle.record_place()
        if not res.ok:
            log.error("주문 실패 %s: %s", req, res.error)
        return res

    def _check_self_trade(self, req: OrderRequest) -> None:
        """내 매수·매도 주문이 서로 체결되지 않게 한다 (Bybit 계정 SMP 설정과 이중으로 막는다)."""
        if req.price is None:
            return
        for o in self.ex.open_orders(req.symbol):
            if o.side == req.side or o.price is None:
                continue
            crosses = req.price >= o.price if req.side == "Buy" else req.price <= o.price
            if crosses:
                raise ExecutionRefused(f"자기체결 위험: {req.side} {req.price} vs 기존 {o.side} {o.price}")

    def execute(self, plan: TradePlan, decision: RiskDecision, human_approved: bool = False) -> LiveTrade:
        if not decision.approved or decision.plan_id != plan.id:
            raise ExecutionRefused("리스크 게이트 승인 없는 매매안")
        if decision.requires_human_approval and not human_approved:
            raise ExecutionRefused("사람 승인 필요")
        if plan.symbol in self.live:
            raise ExecutionRefused("같은 종목 진행 중 매매안 존재")

        inst = self.ex.instrument(plan.symbol)
        self.ex.ensure_isolated(plan.symbol)
        self.ex.set_leverage(plan.symbol, plan.leverage)
        side = "Buy" if plan.side == Side.LONG else "Sell"
        stop = round_step(plan.stop_price, inst.tick_size)
        ids = []
        for k, leg in enumerate(plan.entries):
            price = round_step(plan.price_at(leg.offset_pct), inst.tick_size)
            qty = floor_step(decision.notional * leg.weight / price, inst.qty_step)
            if qty < inst.min_qty or qty * price < inst.min_notional:
                log.warning("%s 진입 %d차 수량 %.6f 이 최소 주문 미만이라 생략", plan.symbol, k + 1, qty)
                continue
            res = self._place(OrderRequest(plan.symbol, side, qty, price, stop_loss=stop,
                                           client_id=f"{plan.id}-e{k + 1}", tag=plan.strategy))
            if res.ok:
                ids.append(res.order_id)
        if not ids:
            raise ExecutionRefused("유효한 진입 주문이 없다")
        lt = LiveTrade(plan, decision, ids)
        self.live[plan.symbol] = lt
        return lt

    def on_position_update(self, symbol: str) -> None:
        """체결된 수량에 맞춰 익절 주문을 (재)배치하고, 추적 손절을 등록한다."""
        lt = self.live.get(symbol)
        if not lt:
            return
        pos = next((p for p in self.ex.positions() if p.symbol == symbol), None)
        if pos is None:
            return
        qty = pos.notional / pos.entry_price
        if abs(qty - lt.tp_placed_for_qty) < 1e-12:
            return
        for oid in lt.tp_order_ids:
            if self.ex.cancel_order(symbol, oid):
                self.throttle.record_cancel()
        lt.tp_order_ids.clear()
        inst = self.ex.instrument(symbol)
        close_side = "Sell" if lt.plan.side == Side.LONG else "Buy"
        for k, tp in enumerate(lt.plan.take_profits):
            if tp.trailing:
                dist = round_step(pos.entry_price * tp.trailing_pct / 100, inst.tick_size)
                self.ex.set_trailing_stop(symbol, dist)
                continue
            price = round_step(lt.plan.price_at(tp.offset_pct), inst.tick_size)
            q = floor_step(qty * tp.weight, inst.qty_step)
            if q < inst.min_qty:
                continue
            res = self._place(OrderRequest(symbol, close_side, q, price, reduce_only=True,
                                           client_id=f"{lt.plan.id}-tp{k + 1}-{int(time.time())}"))
            if res.ok:
                lt.tp_order_ids.append(res.order_id)
        lt.tp_placed_for_qty = qty

    def cancel_unfilled_entries(self, symbol: str) -> int:
        lt = self.live.get(symbol)
        n = 0
        for oid in lt.entry_order_ids if lt else []:
            if self.ex.cancel_order(symbol, oid):
                self.throttle.record_cancel()
                n += 1
        return n

    def forget(self, symbol: str) -> None:
        self.live.pop(symbol, None)
