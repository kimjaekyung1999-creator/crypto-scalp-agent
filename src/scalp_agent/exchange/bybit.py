"""Bybit V5 실거래/테스트넷 어댑터 (공식 SDK pybit).

보안 원칙:
- API 키는 환경변수(BYBIT_API_KEY / BYBIT_API_SECRET)나 비밀 관리 도구에서만 읽는다.
- 키에는 조회·거래 권한만 주고 출금 권한은 끄며, IP 화이트리스트를 건다.
- 봇 전용 서브 계정에 운용 자금만 넣는다.
- LLM 에이전트는 이 모듈을 직접 호출하지 않는다 (실행 엔진만 사용).
"""

from __future__ import annotations

import os
from functools import lru_cache

from scalp_agent.exchange.base import Instrument, OpenOrder, OrderRequest, OrderResult
from scalp_agent.models import Position, Side


def _fmt(x: float) -> str:
    return f"{x:.10f}".rstrip("0").rstrip(".")


class BybitExchange:
    name = "bybit"

    def __init__(self, testnet: bool = True, api_key: str | None = None, api_secret: str | None = None,
                 recv_window: int = 5000):
        from pybit.unified_trading import HTTP  # 선택 의존성: pip install .[live]

        key = api_key or os.environ.get("BYBIT_API_KEY")
        secret = api_secret or os.environ.get("BYBIT_API_SECRET")
        if not key or not secret:
            raise RuntimeError("BYBIT_API_KEY / BYBIT_API_SECRET 환경변수가 필요하다")
        self.testnet = testnet
        self.http = HTTP(testnet=testnet, api_key=key, api_secret=secret, recv_window=recv_window)
        self._margin_mode_set = False

    @staticmethod
    def _ok(resp: dict) -> dict:
        if resp.get("retCode") != 0:
            raise RuntimeError(f"Bybit 오류 {resp.get('retCode')}: {resp.get('retMsg')}")
        return resp["result"]

    # --- 조회
    def equity_usdt(self) -> float:
        r = self._ok(self.http.get_wallet_balance(accountType="UNIFIED"))
        acct = r["list"][0]
        return float(acct.get("totalEquity") or 0)

    def positions(self) -> list[Position]:
        r = self._ok(self.http.get_positions(category="linear", settleCoin="USDT"))
        out = []
        for p in r["list"]:
            size = float(p.get("size") or 0)
            if size == 0:
                continue
            out.append(Position(
                symbol=p["symbol"], side=Side.LONG if p["side"] == "Buy" else Side.SHORT,
                notional=float(p.get("positionValue") or 0), entry_price=float(p.get("avgPrice") or 0),
                stop_price=float(p["stopLoss"]) if p.get("stopLoss") not in (None, "", "0") else None,
                leverage=float(p.get("leverage") or 1),
                margin_mode="isolated" if str(p.get("tradeMode")) == "1" else "cross",
            ))
        return out

    def open_orders(self, symbol: str | None = None) -> list[OpenOrder]:
        kw = {"category": "linear"}
        kw.update({"symbol": symbol} if symbol else {"settleCoin": "USDT"})
        r = self._ok(self.http.get_open_orders(**kw))
        return [OpenOrder(o["orderId"], o["symbol"], o["side"], float(o["price"]) if o.get("price") else None,
                          float(o["qty"]), bool(o.get("reduceOnly")), o.get("orderLinkId", ""))
                for o in r["list"]]

    @lru_cache(maxsize=512)  # noqa: B019
    def instrument(self, symbol: str, category: str = "linear") -> Instrument:
        r = self._ok(self.http.get_instruments_info(category=category, symbol=symbol))
        i = r["list"][0]
        lot, pf = i["lotSizeFilter"], i["priceFilter"]
        return Instrument(symbol, float(pf["tickSize"]), float(lot["qtyStep"]), float(lot["minOrderQty"]),
                          float(lot.get("minNotionalValue") or 5))

    def fee_rates(self, symbol: str, category: str = "linear") -> tuple[float, float]:
        r = self._ok(self.http.get_fee_rates(category=category, symbol=symbol))
        f = r["list"][0]
        return float(f["makerFeeRate"]), float(f["takerFeeRate"])

    # --- 설정
    def set_leverage(self, symbol: str, leverage: float) -> None:
        try:
            self._ok(self.http.set_leverage(category="linear", symbol=symbol,
                                            buyLeverage=_fmt(leverage), sellLeverage=_fmt(leverage)))
        except Exception as e:  # 110043: 이미 같은 레버리지
            if "110043" not in str(e):
                raise

    def ensure_isolated(self, symbol: str) -> None:
        # 통합 계정(UTA)은 계정 단위 증거금 모드
        if self._margin_mode_set:
            return
        try:
            self._ok(self.http.set_margin_mode(setMarginMode="ISOLATED_MARGIN"))
        except Exception as e:
            if "already" not in str(e).lower() and "110026" not in str(e):
                raise
        self._margin_mode_set = True

    # --- 주문
    def place_order(self, req: OrderRequest) -> OrderResult:
        kw = {
            "category": req.category, "symbol": req.symbol, "side": req.side,
            "orderType": "Limit" if req.price is not None else "Market", "qty": _fmt(req.qty),
            "reduceOnly": req.reduce_only, "positionIdx": 0,
        }
        if req.price is not None:
            kw["price"] = _fmt(req.price)
            kw["timeInForce"] = "PostOnly" if req.post_only else "GTC"
        if req.client_id:
            kw["orderLinkId"] = req.client_id
        if req.stop_loss is not None:  # 진입과 동시에 서버 손절 등록
            kw.update(stopLoss=_fmt(req.stop_loss), slTriggerBy="MarkPrice", tpslMode="Partial",
                      slOrderType="Market")
        if req.take_profit is not None:
            kw.update(takeProfit=_fmt(req.take_profit), tpTriggerBy="LastPrice", tpslMode="Partial",
                      tpOrderType="Limit", tpLimitPrice=_fmt(req.take_profit))
        try:
            r = self._ok(self.http.place_order(**kw))
            return OrderResult(True, r.get("orderId", ""), r.get("orderLinkId", ""))
        except Exception as e:  # noqa: BLE001
            return OrderResult(False, client_id=req.client_id, error=str(e))

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        try:
            self._ok(self.http.cancel_order(category="linear", symbol=symbol, orderId=order_id))
            return True
        except Exception:  # noqa: BLE001
            return False

    def cancel_all(self, symbol: str | None = None) -> int:
        kw = {"category": "linear"}
        kw.update({"symbol": symbol} if symbol else {"settleCoin": "USDT"})
        r = self._ok(self.http.cancel_all_orders(**kw))
        return len(r.get("list", []))

    def close_position_market(self, symbol: str) -> OrderResult:
        for p in self.positions():
            if p.symbol == symbol:
                qty = p.notional / p.entry_price
                inst = self.instrument(symbol)
                from scalp_agent.exchange.base import floor_step

                return self.place_order(OrderRequest(
                    symbol, "Sell" if p.side == Side.LONG else "Buy", floor_step(qty, inst.qty_step) or qty,
                    None, post_only=False, reduce_only=True, client_id=f"kill-{symbol}"))
        return OrderResult(False, error="포지션 없음")

    def set_trailing_stop(self, symbol: str, distance: float) -> bool:
        try:
            self._ok(self.http.set_trading_stop(category="linear", symbol=symbol, positionIdx=0,
                                                tpslMode="Full", trailingStop=_fmt(distance)))
            return True
        except Exception:  # noqa: BLE001
            return False
