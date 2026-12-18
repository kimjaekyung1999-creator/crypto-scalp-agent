import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr, daily_ohlc
from scalp_agent.backtest.strategies.base import Strategy, day_positions, map_daily


class VolBreakout(Strategy):
    """기준 시각(UTC 00:00) 시가 ± k x 전일 고저폭을 돌파하면 같은 방향 진입.
    다음 기준 시각 또는 손절 시 청산. 롱·숏 양방향. 하루 1회."""

    name = "vol_breakout"
    grade_target = "B"
    evidence = "널리 쓰이는 기법"
    param_space = {"k": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8], "atr_mult": [1.0, 2.0, 3.0]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, k: float, atr_mult: float) -> Signals:
        n = len(bars)
        sig = Signals(n)
        d = daily_ohlc(bars)
        rng = map_daily((d["high"] - d["low"]).shift(1), bars.index)
        dopen = map_daily(d["open"], bars.index)
        c = bars["close"].to_numpy(float)
        up, dn = dopen + k * rng, dopen - k * rng
        long_c = c > up
        short_c = c < dn
        trig = long_c | short_c
        _, codes, next_first = day_positions(bars.index)
        first_trig = trig & (pd.Series(trig.astype(int)).groupby(codes).cumsum().to_numpy() == 1)
        ok = first_trig & (next_first > np.arange(n) + 1) & np.isfinite(rng)
        a = atr(bars).to_numpy(float)
        sig.side[ok & long_c] = 1
        sig.side[ok & short_c] = -1
        sig.stop_dist[ok] = atr_mult * a[ok]
        sig.exit_at[ok] = next_first[ok]
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig
