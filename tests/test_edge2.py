import numpy as np
import pytest

from scalp_agent.backtest.resample import resample_bars
from scalp_agent.backtest.strategies.edge2 import CANDIDATES_2
from tests.synth import synth_bars


@pytest.mark.parametrize("name", list(CANDIDATES_2))
def test_signals_do_not_use_future_bars(name):
    """앞부분만 잘라 계산한 신호가 전체로 계산한 신호의 앞부분과 같아야 한다 (미래 정보 차단)."""
    strat = CANDIDATES_2[name]
    raw = synth_bars(days=400, seed=11, vol=0.02)
    bars = raw if strat.timeframe == "60" else resample_bars(raw, strat.timeframe)
    for p in strat.grid()[:3]:
        full = strat.signals(bars, **p)
        k = int(len(bars) * 0.7)
        part = strat.signals(bars.iloc[:k], **p)
        m = slice(0, k - 1)
        assert np.array_equal(full.side[m], part.side[m])
        assert np.allclose(full.stop_dist[m], part.stop_dist[m], equal_nan=True)
        assert np.array_equal(full.exit_long[m], part.exit_long[m])


def test_extreme_move_long_has_no_shorts():
    strat = CANDIDATES_2["extreme_move_long"]
    bars = synth_bars(days=300, seed=5, vol=0.03)
    sig = strat.signals(bars, k=1.5, mode="revert", atr_mult=1.5)
    assert (sig.side >= 0).all()
