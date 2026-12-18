import numpy as np
import pandas as pd
import pytest
from synth import synth_bars

from scalp_agent.backtest.portfolio import (
    Panel,
    asset_returns,
    build_panel,
    portfolio_pnl,
    walk_forward_weights,
)
from scalp_agent.backtest.portfolio_strategies import STRATEGIES, _hold, _rank_long_short
from scalp_agent.backtest.resample import resample_bars


def test_pnl_uses_previous_day_weights_and_charges_turnover():
    idx = pd.date_range("2025-01-01", periods=4, freq="D", tz="UTC")
    ret = pd.DataFrame({"A": [0.0, 0.10, -0.05, 0.02]}, index=idx)
    w = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0]}, index=idx)
    p = portfolio_pnl(w, ret, cost_per_turnover=0.001)
    # day0 결정 -> day1 수익. day0 진입 회전율 1, day2 청산 회전율 1
    assert p["gross"].tolist() == pytest.approx([0.0, 0.10, -0.05, 0.0])
    assert p["turnover"].tolist() == pytest.approx([1.0, 0.0, 1.0, 0.0])
    assert p["net"].iloc[0] == pytest.approx(-0.001)


def test_rank_long_short_is_dollar_neutral_and_needs_enough_names():
    score = pd.DataFrame([[1, 2, 3, 4, 5, 6], [1, 2, np.nan, np.nan, np.nan, np.nan]],
                         columns=list("ABCDEF"), dtype=float)
    w = _rank_long_short(score, k=2, long_high=True)
    assert w.iloc[0].sum() == pytest.approx(0.0)
    assert w.iloc[0].abs().sum() == pytest.approx(1.0)
    assert w.iloc[0]["F"] > 0 and w.iloc[0]["A"] < 0
    assert (w.iloc[1] == 0).all()  # 종목 2개 < 2k


def test_hold_only_changes_on_rebalance_days():
    w = pd.DataFrame({"A": [1.0, -1.0, -1.0, 1.0, 1.0]})
    assert _hold(w, 3)["A"].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]


def test_funding_sign_short_receives():
    idx = pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC")
    z = pd.DataFrame({"A": [0.0] * 3}, index=idx)
    f = pd.DataFrame({"A": [0.001] * 3}, index=idx)
    p = Panel(close=z + 1, ret=z, funding=f)
    ar = asset_returns(p, "directional")
    pnl = portfolio_pnl(pd.DataFrame({"A": [-1.0] * 3}, index=idx), ar, 0.0)
    assert pnl["gross"].iloc[1] == pytest.approx(0.001)
    with pytest.raises(ValueError):
        asset_returns(p, "basis_arb")  # 현물 데이터 없음


def test_resample_sums_funding_and_keeps_last_oi():
    b = synth_bars(days=2)
    d = resample_bars(b, "1D")
    assert len(d) == 2
    assert d["funding_rate"].iloc[0] == pytest.approx(0.0003)
    assert d["open_interest"].iloc[0] == b["open_interest"].iloc[23]
    assert d["high"].iloc[0] == b["high"].iloc[:24].max()


def test_weight_strategies_fail_on_random_walk():
    bars = {f"S{i}": synth_bars(days=800, seed=i) for i in range(8)}
    panel = build_panel(bars)
    for strat in STRATEGIES:
        if strat.asset != "directional":
            continue
        r = walk_forward_weights(strat, panel, 0.001, 0.0, "2024-01-01", "2026-03-10")
        assert r.row["판정"].startswith("탈락"), strat.name
