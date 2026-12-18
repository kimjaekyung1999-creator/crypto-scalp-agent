import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import adx, atr, bollinger
from scalp_agent.backtest.strategies.base import Strategy


class MeanReversion(Strategy):
    """대조군. 볼린저 밴드 이탈 후 중심선 회귀를 노림. ADX < 20 횡보 구간만."""

    name = "mean_reversion"
    grade_target = "B"
    evidence = "비교 기준 (널리 쓰이는 기법)"
    param_space = {"period": [20], "width": [2.0, 2.5, 3.0], "adx_max": [20], "atr_mult": [2.0]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, period: int, width: float, adx_max: float, atr_mult: float) -> Signals:
        sig = Signals(len(bars))
        lb, mid, ub = bollinger(bars["close"], period, width)
        c = bars["close"]
        calm = (adx(bars) < adx_max).to_numpy()
        a = atr(bars).to_numpy(float)
        long_c = ((c < lb).to_numpy()) & calm
        short_c = ((c > ub).to_numpy()) & calm
        sig.side[long_c] = 1
        sig.side[short_c] = -1
        sig.exit_long[:] = (c >= mid).to_numpy()
        sig.exit_short[:] = (c <= mid).to_numpy()
        m = sig.side != 0
        sig.stop_dist[m] = atr_mult * a[m]
        sig.side[~np.isfinite(sig.stop_dist)] = 0
        return sig
