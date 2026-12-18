import numpy as np
import pandas as pd
import pytest

from scalp_agent.backtest.engine import CostModel, Signals, apply_costs, run_signals
from scalp_agent.backtest.stats import (
    deflated_sharpe,
    expected_max_sharpe,
    max_drawdown,
    monte_carlo_drawdown,
)
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.backtest.walkforward import make_windows, walk_forward
from tests.synth import synth_bars


def bars_from(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    df["funding_rate"] = 0.0
    return df


FLAT = [100, 100.5, 99.5, 100]


def test_next_open_fill_and_stop():
    b = bars_from([FLAT, [101, 101, 100, 100.5], [100.5, 100.6, 97, 98], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 2.0  # 체결 101, 손절 99
    t = run_signals(b, s)
    assert len(t) == 1
    r = t.iloc[0]
    assert r.entry_price == 101 and r.reason == "stop" and r.exit_price == 99
    assert r.gross_ret == pytest.approx(99 / 101 - 1)


def test_gap_through_stop_fills_at_open():
    b = bars_from([FLAT, [100, 100.2, 99.8, 100], [95, 96, 94, 95], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 2.0
    assert run_signals(b, s).iloc[0].exit_price == 95


def test_stop_before_tp_same_bar():
    b = bars_from([FLAT, [100, 100.1, 99.9, 100], [100, 105, 95, 100], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0], s.tp_dist[0] = 1, 2.0, 2.0
    assert run_signals(b, s).iloc[0].reason == "stop"


def test_short_tp_limit():
    b = bars_from([FLAT, [100, 100.1, 99.9, 100], [100, 100.2, 97, 98], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0], s.tp_dist[0] = -1, 2.0, 2.0
    r = run_signals(b, s).iloc[0]
    assert r.reason == "tp" and r.exit_kind == "limit" and r.exit_price == 98
    assert r.gross_ret == pytest.approx(0.02)


def test_time_exit_and_funding():
    b = bars_from([FLAT] * 6)
    b["funding_rate"] = [0, 0, 0.001, 0, 0, 0]
    s = Signals(len(b))
    s.side[0], s.stop_dist[0], s.exit_at[0] = 1, 5.0, 4
    r = run_signals(b, s).iloc[0]
    assert r.reason == "time" and r.exit_time == b.index[4]
    assert r.funding_ret == pytest.approx(-0.001)  # 롱이 양(+) 펀딩을 낸다


def test_signal_exit_and_reversal():
    b = bars_from([FLAT] * 6)
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 5.0
    s.exit_long[2] = True
    s.side[2], s.stop_dist[2] = -1, 5.0  # 같은 봉에서 반전 신호
    t = run_signals(b, s)
    assert list(t.side) == [1, -1]
    assert t.iloc[0].exit_time == t.iloc[1].entry_time == b.index[3]


def test_liquidation_by_leverage():
    b = bars_from([FLAT, [100, 100.1, 99.9, 100], [100, 100, 70, 72], FLAT])
    s = Signals(len(b))
    s.side[0] = 1  # 손절 없음
    t = run_signals(b, s)
    assert t.iloc[0].mae == pytest.approx(0.30)
    c = CostModel()
    assert not apply_costs(t, c, 1).iloc[0].liquidated
    lv5 = apply_costs(t, c, 5).iloc[0]
    assert lv5.liquidated and lv5.eq_ret == -1.0


def test_costs_taker_vs_maker():
    b = bars_from([FLAT, [100, 100.1, 99.9, 100], [100, 100.2, 97, 98], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0], s.tp_dist[0] = -1, 2.0, 2.0
    t = run_signals(b, s)
    taker = apply_costs(t, CostModel(slippage=0.0005), 1).iloc[0].net_ret
    maker = apply_costs(t, CostModel(slippage=0.0005, maker_entries=True), 1).iloc[0].net_ret
    assert taker == pytest.approx(0.02 - 0.00055 * 2 - 0.0005)
    assert maker == pytest.approx(0.02 - 0.0002 * 2)


@pytest.mark.parametrize("name", list(REGISTRY))
def test_strategies_no_lookahead(name):
    """앞부분만 잘라 계산한 신호가 전체로 계산한 신호와 같아야 한다 (미래 데이터 누수 없음)."""
    strat = REGISTRY[name]
    bars = synth_bars(days=150, seed=3, vol=0.02)
    p = strat.grid()[0]
    full = strat.signals(bars, **p)
    cut = 24 * 120 + 7
    part = strat.signals(bars.iloc[:cut], **p)
    # 마지막 날은 '다음 날 첫 봉' 정보가 잘려 다를 수 있으므로 전날까지 비교
    m = cut - 48
    np.testing.assert_array_equal(full.side[:m], part.side[:m])
    np.testing.assert_allclose(full.stop_dist[:m], part.stop_dist[:m], equal_nan=True)


@pytest.mark.parametrize("name", list(REGISTRY))
def test_strategies_produce_trades(name):
    strat = REGISTRY[name]
    bars = synth_bars(days=200, seed=1, vol=0.015)
    total = sum(len(run_signals(bars, strat.signals(bars, **p))) for p in strat.grid()[:4])
    assert total > 0


def test_stats():
    assert max_drawdown([1, 2, 1, 1.5]) == pytest.approx(0.5)
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0
    rng = np.random.default_rng(0)
    good = rng.normal(0.003, 0.01, 700)
    noise = rng.normal(0, 0.01, 700)
    assert deflated_sharpe(good, 10, rng.normal(0, 0.03, 10)) > 0.95
    assert deflated_sharpe(noise, 100, rng.normal(0, 0.05, 100)) < 0.5
    mc = monte_carlo_drawdown(rng.normal(0.001, 0.02, 300), 200)
    assert 0 < mc["median"] <= mc["p95"] < 1


def test_windows():
    w = make_windows(pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))
    assert w[0][2] == pd.Timestamp("2025-01-01", tz="UTC")
    assert w[-1][3] == pd.Timestamp("2026-12-01", tz="UTC")
    assert len(w) == 8


def test_walk_forward_runs():
    bars = {f"S{i}USDT": synth_bars(days=500, seed=i, vol=0.012) for i in range(3)}
    res = walk_forward(REGISTRY["extreme_move"], bars, leverage=1, cost=CostModel())
    assert res.n_trials == 8 and res.windows
    assert {r["종목"] for r in res.rows} == {"ALL", "S0USDT", "S1USDT", "S2USDT"}
    # 랜덤워크에서는 통과하면 안 된다
    assert res.rows[0]["판정"].startswith("탈락")


# ---------------------------------------------------------------- 지정가 체결
from scalp_agent.backtest.engine import ExecConfig  # noqa: E402


def test_limit_entry_needs_trade_through():
    # 신호 봉 종가 100. 다음 봉 저가 100 (터치만) -> 미체결, 그다음 봉 저가 99.9 -> 체결
    b = bars_from([FLAT, [100.2, 100.5, 100, 100.3], [100.3, 100.4, 99.9, 100], FLAT, FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 5.0
    t = run_signals(b, s, cfg=ExecConfig(entry="limit", entry_timeout=1))
    assert t.empty and t.attrs["missed"] == 1
    t = run_signals(b, s, cfg=ExecConfig(entry="limit", entry_timeout=2))
    r = t.iloc[0]
    assert r.entry_kind == "limit" and r.entry_price == 100 and r.entry_time == b.index[2]


def test_limit_entry_fallback_market():
    b = bars_from([FLAT, [101, 102, 100.5, 101.5], [101.5, 102, 101, 101.8], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 5.0
    r = run_signals(b, s, cfg=ExecConfig(entry="limit", fallback="market")).iloc[0]
    assert r.entry_kind == "market" and r.entry_price == 101.5 and r.entry_time == b.index[2]


def test_limit_entry_offset_short():
    b = bars_from([FLAT, [100, 100.3, 99.8, 100], FLAT, FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = -1, 5.0
    r = run_signals(b, s, cfg=ExecConfig(entry="limit", entry_offset=0.002)).iloc[0]
    assert r.entry_price == pytest.approx(100.2)  # 숏은 종가보다 위에 지정가


def test_limit_exit_and_fallback():
    rows = [FLAT, [100, 100.2, 99.8, 100], [100, 100.4, 99.9, 100.1], [100.1, 100.3, 99.5, 99.6], FLAT, FLAT]
    b = bars_from(rows)
    s = Signals(len(b))
    s.side[0], s.stop_dist[0], s.exit_at[0] = 1, 5.0, 2
    r = run_signals(b, s, cfg=ExecConfig(exit="limit", exit_offset=0.001)).iloc[0]
    assert r.exit_kind == "limit" and r.exit_price == pytest.approx(100.1) and r.reason == "time"
    # 지정가 100.5 는 시한 안에 안 닿음 -> 다음 봉 시가 시장가
    r = run_signals(b, s, cfg=ExecConfig(exit="limit", exit_offset=0.005)).iloc[0]
    assert r.exit_kind == "market" and r.exit_price == 100.1


def test_costs_by_kind():
    b = bars_from([FLAT, [100.2, 100.5, 99.5, 100.3], [100.3, 100.4, 97, 98], FLAT])
    s = Signals(len(b))
    s.side[0], s.stop_dist[0] = 1, 2.0
    t = run_signals(b, s, cfg=ExecConfig(entry="limit"))  # 지정가 진입 100, 손절 98 시장가
    net = apply_costs(t, CostModel(slippage=0.0005, by_kind=True), 1).iloc[0].net_ret
    assert net == pytest.approx(-0.02 - 0.0002 - 0.00055 - 0.0005)
