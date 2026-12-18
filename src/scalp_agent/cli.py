"""명령줄 진입점.

  scalp-agent download  --start 2024-01-01 --end 2026-11-30 [--symbols ...] [--pick-alts]
  scalp-agent universe
  scalp-agent backtest  [--symbols ...] [--strategies ...] [--leverages 1 3 5]
  scalp-agent cycle     --symbols BTCUSDT ETHUSDT   (드라이런: 모의 거래소, 실행하지 않음)
"""

from __future__ import annotations

import argparse
import json
import logging


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="scalp-agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--start", default="2024-01-01")
    d.add_argument("--end", default="2026-11-30")
    d.add_argument("--symbols", nargs="*")
    d.add_argument("--pick-alts", action="store_true", help="기간 거래대금 상위 알트 5개 추가")
    sub.add_parser("universe")
    b = sub.add_parser("backtest")
    b.add_argument("--symbols", nargs="*")
    b.add_argument("--strategies", nargs="*")
    b.add_argument("--leverages", nargs="*", type=float, default=[1, 3, 5])
    b.add_argument("--start", default="2024-01-01")
    b.add_argument("--end", default="2026-11-30")
    b.add_argument("--exchange", default="bybit", choices=["bybit", "binance"],
                   help="binance = 예비(대리) 백테스트. 실전 레지스트리에서 제외")
    db = sub.add_parser("download-binance", help="Binance USDⓈ-M 공개 덤프 (예비 백테스트용)")
    db.add_argument("--start", default="2024-01-01")
    db.add_argument("--end", default="2026-11-30")
    db.add_argument("--symbols", nargs="*")
    c = sub.add_parser("cycle")
    c.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from scalp_agent.data.bybit_public import BybitPublic
    from scalp_agent.data.downloader import CORE_SYMBOLS, download_symbol, pick_backtest_symbols
    from scalp_agent.data.store import ParquetStore

    store = ParquetStore()
    if args.cmd == "download":
        with BybitPublic() as api:
            symbols = list(args.symbols or CORE_SYMBOLS)
            if args.pick_alts:
                meta = pick_backtest_symbols(api, store, args.start, args.end)
                symbols += [s for s in meta["alts"] if s not in symbols]
                print(json.dumps(meta, indent=2, ensure_ascii=False))
            for s in symbols:
                download_symbol(api, store, s, args.start, args.end)
    elif args.cmd == "download-binance":
        from scalp_agent.data.binance_vision import download_binance, pick_alts_by_turnover

        bstore = ParquetStore(exchange="binance")
        symbols = list(args.symbols or CORE_SYMBOLS)
        if not args.symbols:
            alts = pick_alts_by_turnover(args.start, args.end)
            symbols += list(alts)
            meta = {"core": CORE_SYMBOLS, "alts": list(alts), "source": "binance_um_proxy"}
            bstore.root.mkdir(parents=True, exist_ok=True)
            (bstore.root / "backtest_universe.json").write_text(json.dumps(meta, indent=1))
        download_binance(symbols, args.start, args.end, bstore)
    elif args.cmd == "universe":
        from scalp_agent.config import load_universe_rules
        from scalp_agent.data.universe import select_universe

        with BybitPublic() as api:
            u = select_universe(api.tickers(), api.instruments(), load_universe_rules())
        print(u.to_string())
    elif args.cmd == "backtest":
        from scalp_agent.backtest.runner import run_backtests

        store = ParquetStore(exchange=args.exchange)
        symbols = args.symbols
        if not symbols:
            meta_p = store.root / "backtest_universe.json"
            symbols = CORE_SYMBOLS + (json.loads(meta_p.read_text())["alts"] if meta_p.exists() else [])
        r = run_backtests(symbols, args.strategies, tuple(args.leverages), args.start, args.end, store,
                          data_source=args.exchange)
        print(f"결과: {r['dir']}")
    elif args.cmd == "cycle":
        _dry_cycle(args.symbols, store)


def _dry_cycle(symbols, store):
    from scalp_agent.agents.approval import AutoReject
    from scalp_agent.agents.commander import Commander
    from scalp_agent.agents.orchestrator import AccountTracker, Orchestrator
    from scalp_agent.agents.registry import BacktestRegistry
    from scalp_agent.agents.reporters import ChartAgent, DerivativesAgent, MarketDataAgent
    from scalp_agent.config import DATA_DIR, load_risk_limits
    from scalp_agent.data.store import load_bars
    from scalp_agent.exchange.paper import PaperExchange
    from scalp_agent.risk.gate import RiskGate

    limits = load_risk_limits()
    registry = BacktestRegistry.latest()
    passed = {s: registry.get(s, 1)["params"] for s in registry.passed_strategies()}
    approval = AutoReject()
    orch = Orchestrator(
        reporters=[MarketDataAgent(), DerivativesAgent(), ChartAgent(passed)],
        commander=Commander(registry, limits), gate=RiskGate(limits), exchange=PaperExchange(),
        approval=approval, tracker=AccountTracker(DATA_DIR / "paper_account.json"),
        bars_provider=lambda s: load_bars(store, s, "60").iloc[-24 * 120:],
    )
    out = orch.run_cycle(symbols)
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    for text in approval.seen:
        print(text)


if __name__ == "__main__":
    main()
