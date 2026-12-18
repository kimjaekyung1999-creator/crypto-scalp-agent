import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr, ema
from scalp_agent.backtest.strategies.base import Strategy, high_vol


class TrendEMA(Strategy):
    """1시간봉 EMA 단기/장기 교차로 진입, ATR 손절 + 추적 손절, 반대 교차 시 청산.
    OI 필터: 최근 24봉 미결제약정이 늘었을 때만 진입."""

    name = "trend_ema"
    grade_target = "B"
    evidence = "추세 추종은 널리 쓰이는 기법. 필터는 자체 검증 대상"
    param_space = {"fast": [10, 20, 30, 50], "slow": [50, 100, 150, 200],
                   "atr_mult": [1.5, 2.0, 3.0], "oi_filter": [False, True]}
    # vol_filter(고변동 구간만 거래)는 예비 백테스트에서 비용 전 손익을 크게 낮춰 기본 그리드에서 뺐다.
    # 필요하면 param_space 에 "vol_filter": [False, True] 를 추가해 재검증한다 (시도 횟수가 늘어 DSR 에 반영됨).

    @classmethod
    def valid(cls, p):
        return p["fast"] < p["slow"]

    @classmethod
    def signals(cls, bars: pd.DataFrame, fast: int, slow: int, atr_mult: float, oi_filter: bool,
                vol_filter: bool = False) -> Signals:
        sig = Signals(len(bars))
        f, s = ema(bars["close"], fast), ema(bars["close"], slow)
        diff = (f - s).to_numpy(float)
        prev = np.roll(diff, 1)
        prev[0] = np.nan
        up = (diff > 0) & (prev <= 0)
        dn = (diff < 0) & (prev >= 0)
        sig.exit_long[:] = dn
        sig.exit_short[:] = up
        allow = np.ones(len(bars), dtype=bool)
        if oi_filter:
            if "open_interest" not in bars or bars["open_interest"].isna().all():
                return sig  # OI 데이터 없으면 이 조합은 신호 없음
            allow = (bars["open_interest"].pct_change(24, fill_method=None) > 0).to_numpy()
        a = atr(bars).to_numpy(float)
        if vol_filter:
            allow = allow & high_vol(bars)
        sig.side[up & allow] = 1
        sig.side[dn & allow] = -1
        m = sig.side != 0
        sig.stop_dist[m] = atr_mult * a[m]
        sig.trail_dist[m] = atr_mult * a[m]
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig
