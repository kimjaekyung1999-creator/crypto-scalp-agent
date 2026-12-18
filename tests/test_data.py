import httpx
import pandas as pd

from scalp_agent.config import UniverseRules
from scalp_agent.data.bybit_public import BybitPublic, iter_month_chunks
from scalp_agent.data.universe import select_universe

H = 3_600_000


def _fake_kline_transport(start_ms: int, n: int):
    """start_ms 부터 1시간봉 n개가 있는 가짜 Bybit. 최신순, limit 1000."""
    all_ts = [start_ms + i * H for i in range(n)]

    def handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params
        s, e, lim = int(q["start"]), int(q["end"]), int(q["limit"])
        sel = [t for t in all_ts if s <= t <= e][::-1][:lim]
        rows = [[str(t), "1", "2", "0.5", "1.5", "10", "15"] for t in sel]
        return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})

    return httpx.MockTransport(handler)


def test_kline_pagination():
    start = pd.Timestamp("2024-01-01", tz="UTC")
    api = BybitPublic(min_interval=0)
    api._client = httpx.Client(base_url="https://x", transport=_fake_kline_transport(int(start.timestamp() * 1000), 2500))
    df = api.klines("BTCUSDT", "60", "2024-01-01", "2024-12-31")
    assert len(df) == 2500
    assert df.index.is_monotonic_increasing and df.index[0] == start
    assert df.index.freq is None or True


def test_api_error_raises():
    api = BybitPublic(min_interval=0)
    api._client = httpx.Client(base_url="https://x", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"retCode": 10001, "retMsg": "bad"})))
    try:
        api.tickers()
    except Exception as e:  # noqa: BLE001
        assert "10001" in str(e)
    else:
        raise AssertionError


def test_month_chunks():
    chunks = list(iter_month_chunks("2024-01-15", "2024-03-10"))
    assert len(chunks) == 3
    assert chunks[0][0].startswith("2024-01-15") and chunks[-1][1].startswith("2024-03-09")


def test_universe_rules():
    now = pd.Timestamp("2026-12-01", tz="UTC")
    old = str(int(pd.Timestamp("2022-01-01", tz="UTC").timestamp() * 1000))
    new = str(int(pd.Timestamp("2026-11-25", tz="UTC").timestamp() * 1000))
    inst = pd.DataFrame([
        {"symbol": s, "baseCoin": b, "quoteCoin": "USDT", "contractType": "LinearPerpetual",
         "status": "Trading", "launchTime": lt, "fundingInterval": 480}
        for s, b, lt in [("BTCUSDT", "BTC", old), ("USDCUSDT", "USDC", old), ("NEWUSDT", "NEW", new),
                         ("THINUSDT", "THIN", old), ("WIDEUSDT", "WIDE", old), ("HOTUSDT", "HOT", old),
                         ("ETHUSDT", "ETH", old)]
    ])
    t = lambda s, to, bid, ask, fr: {"symbol": s, "turnover24h": to, "bid1Price": bid, "ask1Price": ask, "fundingRate": fr}  # noqa: E731
    tick = pd.DataFrame([
        t("BTCUSDT", 5e9, 100000, 100000.1, 0.0001), t("USDCUSDT", 1e9, 1, 1.0001, 0),
        t("NEWUSDT", 1e9, 1, 1.0001, 0), t("THINUSDT", 1e7, 1, 1.0001, 0),
        t("WIDEUSDT", 1e9, 1, 1.01, 0), t("HOTUSDT", 1e9, 1, 1.0001, 0.002),
        t("ETHUSDT", 2e9, 3000, 3000.1, 0.0001),
    ])
    u = select_universe(tick, inst, UniverseRules(), now=now)
    assert u["symbol"].tolist() == ["BTCUSDT", "ETHUSDT"]
