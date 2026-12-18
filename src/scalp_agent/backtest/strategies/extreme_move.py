import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr, daily_ohlc
from scalp_agent.backtest.strategies.base import Strategy, day_positions


class ExtremeMove(Strategy):
    """일 수익률이 60일 평균 ± k x 표준편차를 넘은 다음 날, 같은 방향(follow) 또는 반대(revert) 진입.
    다음 날 시가 진입, 그다음 날 시가 청산. 근거: Caporale & Plastun (2020). A 후보."""

    name = "extreme_move"
    grade_target = "A"
    evidence = "Caporale & Plastun (2020), BTC·ETH·LTC 이상수익일 이후 모멘텀"
    param_space = {"k": [1.5, 2.0, 2.5, 3.0], "mode": ["follow", "revert"], "atr_mult": [1.5]}

    @classmethod
    def signals(cls, bars: pd.DataFrame, k: float, mode: str, atr_mult: float) -> Signals:
        n = len(bars)
        sig = Signals(n)
        d = daily_ohlc(bars)
        r = d["close"].pct_change()
        mu = r.shift(1).rolling(60).mean()
        sd = r.shift(1).rolling(60).std()
        up, dn = r > mu + k * sd, r < mu - k * sd
        datr = atr(d, 14)
        _, codes, next_first = day_positions(bars.index)
        day_index = bars.index.floor("D")
        uniq = pd.DatetimeIndex(pd.unique(day_index))
        last_pos = np.flatnonzero(np.append(codes[1:] != codes[:-1], True))  # 각 날의 마지막 봉
        direction = 1 if mode == "follow" else -1
        for p in last_pos:
            day = uniq[codes[p]]
            if day not in up.index or next_first[p] < 0:
                continue
            s = 1 if up[day] else (-1 if dn[day] else 0)
            if s == 0 or not np.isfinite(datr.get(day, np.nan)):
                continue
            exit_pos = next_first[next_first[p]] if next_first[p] < n else -1
            if exit_pos < 0:
                continue
            sig.side[p] = s * direction
            sig.stop_dist[p] = atr_mult * datr[day]
            sig.exit_at[p] = exit_pos
        return sig
