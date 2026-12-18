from datetime import timedelta
from types import SimpleNamespace

import pytest

from scalp_agent.agents.approval import AutoReject
from scalp_agent.agents.commander import Commander, CommanderOutput
from scalp_agent.agents.orchestrator import AccountTracker, Orchestrator
from scalp_agent.agents.registry import BacktestRegistry
from scalp_agent.agents.reporters import ChartAgent, DerivativesAgent, MarketDataAgent
from scalp_agent.exchange.paper import PaperExchange
from scalp_agent.execution.engine import ExecutionEngine, ExecutionRefused, OrderThrottle
from scalp_agent.models import AgentReport, EvidenceKind, MarketSnapshot, Stance, utcnow
from scalp_agent.monitor.killswitch import KillSwitch
from scalp_agent.risk.gate import RiskGate
from tests.synth import synth_bars

REG = BacktestRegistry({
    "intraday_momentum|taker|3": {
        "backtest_id": "run:im", "strategy": "intraday_momentum", "scenario": "taker", "leverage": 3,
        "passed": True, "trades": 400, "win_rate": 0.52, "mean_pct": 0.6, "low_pct": -2.5, "high_pct": 3.0,
        "holding_hours_min": 4, "holding_hours_max": 24, "params": {}, "sharpe": 1.8, "dsr": 0.96},
    "trend_ema|taker|3": {
        "backtest_id": "run:te", "strategy": "trend_ema", "scenario": "taker", "leverage": 3, "passed": False,
        "trades": 100, "win_rate": 0.3, "mean_pct": -0.1, "low_pct": -2, "high_pct": 2,
        "holding_hours_min": 4, "holding_hours_max": 24, "params": {}, "sharpe": 0.2, "dsr": 0.1},
})


def rep(kind, stance, strategy=None, symbol="ETHUSDT"):
    return AgentReport(author=kind.value, kind=kind, symbol=symbol, stance=stance, summary="x",
                       strategy=strategy, confidence=0.6, valid_until=utcnow() + timedelta(minutes=30))


class FakeClient:
    """anthropic 클라이언트 대역: beta.messages.parse 만 흉내."""

    def __init__(self, output: dict | None):
        self.calls = []
        self.output = output
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kw):
        self.calls.append(kw)
        parsed = CommanderOutput(**self.output) if self.output else None
        return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed)


def draft(report_ids, strategy="intraday_momentum"):
    return {
        "decision": "trade", "reasoning": "근거 2개 일치", "followups": [],
        "plan": {"symbol": "ETHUSDT", "side": "long", "strategy": strategy, "report_ids": report_ids,
                 "rationale": "장중 모멘텀 + OI 증가", "entries": [{"offset_pct": -0.3, "weight": 0.4},
                 {"offset_pct": -0.8, "weight": 0.3}, {"offset_pct": -1.5, "weight": 0.3}],
                 "stop_offset_pct": -2.5, "take_profits": [
                     {"offset_pct": 1.5, "weight": 0.4, "trailing": False, "trailing_pct": None},
                     {"offset_pct": 3.0, "weight": 0.3, "trailing": False, "trailing_pct": None},
                     {"offset_pct": None, "weight": 0.3, "trailing": True, "trailing_pct": 1.0}],
                 "leverage": 3, "contingency": ["1차 익절 후 손절 본전"], "max_holding_hours": 24,
                 "confidence": 0.65},
    }


@pytest.fixture
def snaps():
    return {"ETHUSDT": MarketSnapshot(symbol="ETHUSDT", last_price=3000, funding_rate_8h=0.0001, slippage=0.0002)}


def test_no_llm_call_without_two_evidence(limits, acct, snaps, tmp_path):
    client = FakeClient(None)
    c = Commander(REG, limits, client=client, log_path=tmp_path / "d.jsonl")
    reports = [rep(EvidenceKind.CHART, Stance.LONG, "intraday_momentum"), rep(EvidenceKind.CHART, Stance.LONG)]
    res = c.decide(reports, snaps, acct)
    assert res.plan is None and not client.calls


def test_unverified_strategy_not_candidate(limits):
    c = Commander(REG, limits, client=FakeClient(None))
    reports = [rep(EvidenceKind.CHART, Stance.LONG, "trend_ema"), rep(EvidenceKind.DERIVATIVES, Stance.LONG)]
    assert c.candidates(reports) == {}


def test_commander_builds_plan_with_backtest_expected(limits, acct, snaps, tmp_path):
    r1, r2 = rep(EvidenceKind.CHART, Stance.LONG, "intraday_momentum"), rep(EvidenceKind.DERIVATIVES, Stance.LONG)
    client = FakeClient(draft([r1.id, r2.id]))
    c = Commander(REG, limits, client=client, log_path=tmp_path / "d.jsonl")
    res = c.decide([r1, r2], snaps, acct)
    assert res.plan is not None, res.note
    assert res.plan.expected.backtest_id == "run:im"  # 예상 수익률은 코드가 레지스트리에서 채움
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert (tmp_path / "d.jsonl").exists()
    # 리스크 게이트 통과
    assert RiskGate(limits).evaluate(res.plan, acct, snaps["ETHUSDT"]).approved


def test_commander_rejects_llm_plan_citing_one_kind(limits, acct, snaps, tmp_path):
    r1 = rep(EvidenceKind.CHART, Stance.LONG, "intraday_momentum")
    r2 = rep(EvidenceKind.DERIVATIVES, Stance.LONG)
    r3 = rep(EvidenceKind.CHART, Stance.LONG)
    client = FakeClient(draft([r1.id, r3.id]))  # 같은 종류 2개만 인용
    res = Commander(REG, limits, client=client, log_path=tmp_path / "d.jsonl").decide([r1, r2, r3], snaps, acct)
    assert res.plan is None and "2개 미만" in res.note


def test_execution_places_entries_with_server_stop(limits, plan, acct, market):
    ex = PaperExchange()
    d = RiskGate(limits).evaluate(plan, acct, market)
    eng = ExecutionEngine(ex)
    lt = eng.execute(plan, d)
    orders = ex.open_orders("ETHUSDT")
    assert len(orders) == 3 and all(o.extra["stop_loss"] == pytest.approx(2925.0) for o in orders)
    assert all(o.side == "Buy" and o.price < 3000 for o in orders)
    assert ("isolated", "ETHUSDT") in ex.log and ("leverage", "ETHUSDT", 3) in ex.log
    # 1차 체결 -> 익절 주문 배치 + 추적 손절
    ex.fill(lt.entry_order_ids[0])
    eng.on_position_update("ETHUSDT")
    tps = [o for o in ex.open_orders("ETHUSDT") if o.reduce_only]
    assert len(tps) == 2 and all(o.side == "Sell" for o in tps)
    assert any(e[0] == "trailing" for e in ex.log)


def test_execution_requires_gate_and_human(limits, plan, acct, market):
    from scalp_agent.config import RiskLimits

    eng = ExecutionEngine(PaperExchange())
    d = RiskGate(RiskLimits()).evaluate(plan, acct, market)  # 사람 승인 필요
    with pytest.raises(ExecutionRefused):
        eng.execute(plan, d)
    d.approved = False
    with pytest.raises(ExecutionRefused):
        eng.execute(plan, d, human_approved=True)


def test_self_trade_prevention():
    from scalp_agent.exchange.base import OrderRequest

    ex = PaperExchange()
    ex.ensure_isolated("X")
    eng = ExecutionEngine(ex)
    eng._place(OrderRequest("X", "Sell", 1, 100.0))
    with pytest.raises(ExecutionRefused):
        eng._place(OrderRequest("X", "Buy", 1, 100.5))


def test_throttle_cancel_ratio():
    t = OrderThrottle(min_orders_for_ratio=5, max_cancel_ratio=0.5)
    for _ in range(5):
        t.record_place(1000)
    for _ in range(4):
        t.record_cancel(1000)
    with pytest.raises(ExecutionRefused):
        t.check_place(1001)


def test_killswitch(limits, plan, acct, market, tmp_path):
    ex = PaperExchange()
    eng = ExecutionEngine(ex)
    lt = eng.execute(plan, RiskGate(limits).evaluate(plan, acct, market))
    ex.fill(lt.entry_order_ids[0])
    ks = KillSwitch(ex, close_positions=True, state_file=tmp_path / "ks.json")
    st = ks.trigger("테스트", "telegram")
    assert st["cancelled"] == 2 and not ex.positions() and ks.engaged
    ks.release("operator")
    assert not ks.engaged


def test_reporters_run():
    bars = synth_bars(days=120, seed=2, vol=0.01)
    for r in (MarketDataAgent(), DerivativesAgent(), ChartAgent({"mean_reversion": {
            "period": 20, "width": 2.0, "adx_max": 20, "atr_mult": 2.0}})):
        out = r.run("ETHUSDT", bars)
        assert all(x.symbol == "ETHUSDT" for x in out)


def test_orchestrator_cycle(limits, tmp_path):
    bars = synth_bars(days=120, seed=4, vol=0.01)
    r1 = rep(EvidenceKind.CHART, Stance.LONG, "intraday_momentum")
    r2 = rep(EvidenceKind.DERIVATIVES, Stance.LONG)

    class Fixed:
        name, kind = "fixed", EvidenceKind.CHART

        def run(self, symbol, b):
            return [r1, r2]

    px = float(bars["close"].iloc[-1])
    client = FakeClient(draft([r1.id, r2.id]))
    ex = PaperExchange(equity=3500)
    approval = AutoReject()
    orch = Orchestrator([Fixed()], Commander(REG, limits, client=client, log_path=tmp_path / "d.jsonl"),
                        RiskGate(limits), ex, approval, AccountTracker(tmp_path / "a.json"),
                        bars_provider=lambda s: bars)
    out = orch.run_cycle(["ETHUSDT"])
    assert out["status"] == "executed", out
    assert len(ex.open_orders("ETHUSDT")) == 3
    assert out["plan"]["reference_price"] == pytest.approx(px)


def test_registry_ignores_proxy_data(tmp_path):
    import json

    (tmp_path / "20261201T000000Z").mkdir()
    (tmp_path / "20261201T000000Z" / "registry.json").write_text(json.dumps(
        {"a": {**REG.entries["intraday_momentum|taker|3"], "data_source": "bybit"}}))
    (tmp_path / "20261218T000000Z_binance").mkdir()
    (tmp_path / "20261218T000000Z_binance" / "registry.json").write_text(json.dumps(
        {"a": {**REG.entries["intraday_momentum|taker|3"], "data_source": "binance", "backtest_id": "proxy"}}))
    reg = BacktestRegistry.latest(tmp_path)
    assert reg.entries["a"]["data_source"] == "bybit"
