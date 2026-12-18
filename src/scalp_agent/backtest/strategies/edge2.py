"""2차 엣지 탐색 후보 (2026-12-18 사전 등록: 파라미터 범위는 실행 전에 고정).

방향: 수수료를 이길 만큼 한 번에 크게 버는 전략 / 거래 횟수가 적은 전략 / 펀딩비를 쓰는 전략.
각 클래스의 timeframe 대로 1시간봉을 합쳐서 넣는다 (resample_bars).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr
from scalp_agent.backtest.strategies.base import Strategy
from scalp_agent.backtest.strategies.extreme_move import ExtremeMove


class DonchianBreakout(Strategy):
    """일봉 종가가 직전 N일 최고가를 넘으면 매수(최저가를 깨면 매도). 추적 손절 + 절반 기간 반대 채널 이탈 시 청산.
    작은 손실을 여러 번 내고 큰 추세 한 번으로 만회하는 구조 (터틀 트레이딩)."""

    name = "donchian_1d"
    grade_target = "B"
    evidence = "채널 돌파 추세 추종 (Donchian, 터틀; Hurst·Ooi·Pedersen 2017 'A Century of Evidence on Trend-Following')"
    timeframe = "1D"
    param_space = {"n": [20, 55], "atr_mult": [2.0, 3.0, 4.0], "direction": ["both", "long"]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, n: int, atr_mult: float, direction: str) -> Signals:
        sig = Signals(len(bars))
        hi = bars["high"].rolling(n).max().shift(1)
        lo = bars["low"].rolling(n).min().shift(1)
        ex_hi = bars["high"].rolling(max(n // 2, 2)).max().shift(1)
        ex_lo = bars["low"].rolling(max(n // 2, 2)).min().shift(1)
        c = bars["close"]
        up = (c > hi).to_numpy()
        dn = (c < lo).to_numpy()
        sig.exit_long[:] = (c < ex_lo).to_numpy()
        sig.exit_short[:] = (c > ex_hi).to_numpy()
        sig.side[up] = 1
        if direction == "both":
            sig.side[dn] = -1
        a = atr(bars, 20).to_numpy(float)
        m = sig.side != 0
        sig.stop_dist[m] = atr_mult * a[m]
        sig.trail_dist[m] = atr_mult * a[m]
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig


class SqueezeBreakout(Strategy):
    """4시간봉 볼린저 밴드 폭이 최근 30일 중 하위 q 수준으로 좁아진 뒤(에너지 축적), 밴드를 뚫는 방향으로 진입.
    손절 = ATR x atr_mult, 익절 = 손절의 rr 배 (손익비 3~5), 최대 5일 보유."""

    name = "squeeze_4h"
    grade_target = "B"
    evidence = "변동성 수축 후 확장 (볼린저 스퀴즈, 널리 알려진 기법)"
    timeframe = "4h"
    param_space = {"q": [0.1, 0.2], "atr_mult": [1.5, 2.5], "rr": [3.0, 5.0]}
    hold_bars = 30

    @classmethod
    def signals(cls, bars: pd.DataFrame, q: float, atr_mult: float, rr: float) -> Signals:
        n = len(bars)
        sig = Signals(n)
        c = bars["close"]
        mid = c.rolling(20).mean()
        sd = c.rolling(20).std()
        bw = 4 * sd / mid
        thr = bw.rolling(180, min_periods=120).quantile(q)
        squeezed = (bw <= thr).astype(float).rolling(6).max().shift(1).fillna(0).to_numpy() > 0
        up = ((c > mid + 2 * sd).to_numpy()) & squeezed
        dn = ((c < mid - 2 * sd).to_numpy()) & squeezed
        a = atr(bars, 14).to_numpy(float)
        sig.side[up] = 1
        sig.side[dn] = -1
        m = sig.side != 0
        sig.stop_dist[m] = atr_mult * a[m]
        sig.tp_dist[m] = rr * atr_mult * a[m]
        pos = np.flatnonzero(m)
        sig.exit_at[pos] = np.where(pos + 1 + cls.hold_bars < n, pos + 1 + cls.hold_bars, -1)
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig


class FundingExtreme(Strategy):
    """하루 펀딩비가 최근 90일 평균보다 z 표준편차 이상 높으면(롱 쏠림) 매도, 낮으면(숏 쏠림) 매수.
    hold 일 보유 후 청산, ATR 손절. 쏠림이 풀리며 되돌아가는 움직임 + 펀딩 수취를 노림. 거래 횟수 적음."""

    name = "funding_extreme_1d"
    grade_target = "B"
    evidence = "펀딩비 = 레버리지 포지션 쏠림 지표, 극단 쏠림 이후 역행 (파생시장 포지셔닝 역발상, 알려진 기법)"
    timeframe = "1D"
    param_space = {"z": [1.5, 2.0, 3.0], "hold": [3, 7], "atr_mult": [2.0, 3.0]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, z: float, hold: int, atr_mult: float) -> Signals:
        n = len(bars)
        sig = Signals(n)
        if "funding_rate" not in bars:
            return sig
        f = bars["funding_rate"].fillna(0.0)
        mu = f.shift(1).rolling(90, min_periods=60).mean()
        sd = f.shift(1).rolling(90, min_periods=60).std()
        zs = ((f - mu) / sd).to_numpy(float)
        a = atr(bars, 14).to_numpy(float)
        sig.side[zs > z] = -1
        sig.side[zs < -z] = 1
        m = sig.side != 0
        sig.stop_dist[m] = atr_mult * a[m]
        pos = np.flatnonzero(m)
        sig.exit_at[pos] = np.where(pos + 1 + hold < n, pos + 1 + hold, -1)
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig


class ExtremeMoveLong(ExtremeMove):
    """급등락 다음 날 전략의 롱 전용판. 1차 결과를 나눠 보다 발견한 것이라 사후 선택이다 -> 확인 검증이 핵심."""

    name = "extreme_move_long"
    grade_target = "C"
    evidence = "Caporale & Plastun (2020) + 1차 결과에서 롱 쪽만 플러스 (사후 발견)"
    timeframe = "60"
    param_space = {"k": [1.5, 2.0, 2.5, 3.0], "mode": ["follow", "revert"], "atr_mult": [1.5]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, k: float, mode: str, atr_mult: float) -> Signals:
        sig = super().signals(bars, k=k, mode=mode, atr_mult=atr_mult)
        sig.side[sig.side < 0] = 0
        return sig


CANDIDATES_2: dict[str, type[Strategy]] = {
    s.name: s for s in (DonchianBreakout, SqueezeBreakout, FundingExtreme, ExtremeMoveLong)
}
