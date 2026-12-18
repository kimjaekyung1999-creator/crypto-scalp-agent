"""포지션 크기와 청산가.

포지션 크기는 레버리지가 아니라 손절폭으로 정한다.
예: 1회 손실 한도 5만 원, 손절폭 2% -> 포지션 250만 원. 레버리지는 증거금을 줄이는 수단일 뿐이다.
"""

from __future__ import annotations


def position_notional(
    equity: float,
    risk_pct: float,
    stop_distance_frac: float,
    fee_rate: float = 0.0,
    slippage: float = 0.0,
) -> float:
    """손절 시 손실(수수료·슬리피지 왕복 포함)이 equity * risk_pct% 가 되는 포지션 금액."""
    if stop_distance_frac <= 0:
        raise ValueError("손절폭은 0보다 커야 한다")
    loss_per_notional = stop_distance_frac + 2 * fee_rate + 2 * slippage
    return equity * (risk_pct / 100) / loss_per_notional


def liquidation_price(entry: float, leverage: float, is_long: bool, mmr: float = 0.005) -> float:
    """격리 증거금 USDT 선물의 근사 청산가 (수수료 차감분은 무시)."""
    if leverage <= 0:
        raise ValueError("레버리지는 0보다 커야 한다")
    if is_long:
        return entry * (1 - 1 / leverage + mmr)
    return entry * (1 + 1 / leverage - mmr)


def liquidation_distance_frac(leverage: float, mmr: float = 0.005) -> float:
    return max(1 / leverage - mmr, 0.0)
