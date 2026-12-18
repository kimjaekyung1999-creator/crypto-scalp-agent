import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr
from scalp_agent.backtest.strategies.base import Strategy, day_positions


class IntradayMomentum(Strategy):
    """UTC 하루 첫 구간(0~h시) 수익률의 부호대로 마지막 구간(UTC 20~24시)에 진입, 24시 청산.
    근거: Shen·Urquhart·Wang (첫 구간 거래량·변동성이 클수록 예측력이 높음). A 후보."""

    name = "intraday_momentum"
    grade_target = "A"
    evidence = "Shen, Urquhart & Wang - Bitcoin intraday time series momentum"
    param_space = {"first_hours": [1, 2, 4], "volume_filter": [False, True], "atr_mult": [3.0]}
    entry_hour = 20

    @classmethod
    def signals(cls, bars: pd.DataFrame, first_hours: int, volume_filter: bool, atr_mult: float) -> Signals:
        n = len(bars)
        sig = Signals(n)
        idx = bars.index
        bar_len = (idx[1] - idx[0]) if n > 1 else pd.Timedelta(hours=1)
        close_time = idx + bar_len
        hours = (close_time - close_time.floor("D")) / pd.Timedelta(hours=1)
        day, codes, next_first = day_positions(idx)
        df = pd.DataFrame({"code": codes, "open": bars["open"].to_numpy(), "close": bars["close"].to_numpy(),
                           "vol": bars["volume"].to_numpy()})
        # 시가 시각이 UTC 0시 ~ h시 미만인 봉들 = 하루 첫 구간
        first = df[(idx.hour < first_hours)]
        g = first.groupby("code")
        r1 = g["close"].last() / g["open"].first() - 1
        cnt = g.size()
        expected_bars = int(pd.Timedelta(hours=first_hours) / bar_len)
        r1 = r1[cnt == expected_bars]
        v1 = g["vol"].sum().reindex(r1.index)
        vol_ok = v1 > v1.shift(1).rolling(20, min_periods=10).median()
        # 마감 시각이 UTC 20:00 인 봉의 마감에 신호 -> 20:00 시가 체결
        at_entry = np.flatnonzero(np.isclose(np.asarray(hours), cls.entry_hour))
        a = atr(bars).to_numpy(float)
        for i in at_entry:
            cd = codes[i]
            if cd not in r1.index or r1[cd] == 0 or next_first[i] <= i + 1:
                continue
            if volume_filter and not bool(vol_ok.get(cd, False)):
                continue
            if not np.isfinite(a[i]):
                continue
            sig.side[i] = 1 if r1[cd] > 0 else -1
            sig.stop_dist[i] = atr_mult * a[i]
            sig.exit_at[i] = next_first[i]
        return sig
