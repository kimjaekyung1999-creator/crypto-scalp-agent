"""코드로 구현한 하위 에이전트들. 모두 같은 AgentReport 양식으로 보고한다.

- 시장 데이터: 가격·거래량·변동성·VWAP
- 파생시장 분석: 펀딩비·미결제약정 (LLM 해석은 총괄이 맡는다)
- 차트 분석: 다중 시간프레임 추세 + 검증된 전략 모듈의 최신 신호
"""

from __future__ import annotations

from datetime import timedelta
from typing import Protocol

import numpy as np
import pandas as pd

from scalp_agent.backtest.indicators import atr, ema
from scalp_agent.backtest.strategies import REGISTRY
from scalp_agent.models import AgentReport, EvidenceKind, Stance, utcnow


class Reporter(Protocol):
    name: str
    kind: EvidenceKind

    def run(self, symbol: str, bars: pd.DataFrame) -> list[AgentReport]: ...


class MarketDataAgent:
    name = "market_data"
    kind = EvidenceKind.MARKET_DATA

    def run(self, symbol: str, bars: pd.DataFrame) -> list[AgentReport]:
        last = bars.iloc[-24:]
        vwap = float((last["close"] * last["volume"]).sum() / max(last["volume"].sum(), 1e-12))
        rv = float(np.log(bars["close"]).diff().iloc[-24 * 7:].std() * np.sqrt(24 * 365))
        px = float(bars["close"].iloc[-1])
        return [AgentReport(
            author=self.name, kind=self.kind, symbol=symbol, stance=Stance.INFO,
            summary=f"{symbol} 가격 {px:.4g}, 24h VWAP 대비 {px / vwap - 1:+.2%}, 연환산 실현변동성 {rv:.0%}",
            evidence={"price": px, "vwap_24h": vwap, "realized_vol_ann": rv,
                      "ret_24h": float(px / bars["close"].iloc[-25] - 1)},
            confidence=1.0, valid_until=utcnow() + timedelta(minutes=15),
        )]


class DerivativesAgent:
    name = "derivatives"
    kind = EvidenceKind.DERIVATIVES

    def __init__(self, extreme_funding_8h: float = 0.0005, oi_lookback: int = 24):
        self.extreme = extreme_funding_8h
        self.lookback = oi_lookback

    def run(self, symbol: str, bars: pd.DataFrame) -> list[AgentReport]:
        fr = bars["funding_rate"][bars["funding_rate"] != 0] if "funding_rate" in bars else pd.Series(dtype=float)
        last_fr = float(fr.iloc[-1]) if len(fr) else 0.0
        oi = bars.get("open_interest")
        if oi is None or oi.dropna().empty:
            return []
        oi_chg = float(oi.iloc[-1] / oi.iloc[-1 - self.lookback] - 1)
        px_chg = float(bars["close"].iloc[-1] / bars["close"].iloc[-1 - self.lookback] - 1)
        stance, conf, note = Stance.NEUTRAL, 0.3, "뚜렷한 신호 없음"
        if abs(last_fr) >= self.extreme:
            stance = Stance.SHORT if last_fr > 0 else Stance.LONG
            conf, note = 0.4, "펀딩비 극단: 한쪽 쏠림 -> 역방향 경계"
        elif oi_chg > 0.02 and abs(last_fr) < self.extreme / 2:
            stance = Stance.LONG if px_chg > 0 else Stance.SHORT
            conf, note = 0.55, "OI 증가 + 펀딩비 중립: 가격 방향으로 신규 자금 유입"
        return [AgentReport(
            author=self.name, kind=self.kind, symbol=symbol, stance=stance,
            summary=f"{note} (펀딩 {last_fr:+.4%}/8h, OI {oi_chg:+.1%}, 가격 {px_chg:+.1%} / {self.lookback}봉)",
            evidence={"funding_8h": last_fr, "oi_change": oi_chg, "price_change": px_chg},
            confidence=conf, valid_until=utcnow() + timedelta(minutes=30),
            counter_scenario="OI 증가가 헤지 포지션이면 방향성 의미 없음",
        )]


class ChartAgent:
    name = "chart"
    kind = EvidenceKind.CHART

    def __init__(self, strategies: dict[str, dict] | None = None):
        # 전략 이름 -> 파라미터 (백테스트 레지스트리에서 통과한 전략만 넣는다)
        self.strategies = strategies or {}

    def run(self, symbol: str, bars: pd.DataFrame) -> list[AgentReport]:
        out = []
        c = bars["close"]
        trend = {}
        for label, rule in (("1h", None), ("4h", "4h"), ("1d", "1D")):
            s = c if rule is None else c.resample(rule).last().dropna()
            if len(s) < 60:
                continue
            trend[label] = int(np.sign(ema(s, 20).iloc[-1] - ema(s, 50).iloc[-1]))
        votes = sum(trend.values())
        stance = Stance.LONG if votes >= 2 else Stance.SHORT if votes <= -2 else Stance.NEUTRAL
        a = float(atr(bars).iloc[-1])
        out.append(AgentReport(
            author=self.name, kind=self.kind, symbol=symbol, stance=stance,
            summary=f"다중 시간프레임 EMA20/50 추세 {trend}", evidence={**{f"trend_{k}": v for k, v in trend.items()}, "atr_1h": a},
            confidence=0.5 if stance != Stance.NEUTRAL else 0.3,
            valid_until=utcnow() + timedelta(hours=1), counter_scenario="횡보장에서는 추세 신호가 자주 틀린다",
        ))
        for name, params in self.strategies.items():
            sig = REGISTRY[name].latest_signal(bars, **params)
            if not sig:
                continue
            out.append(AgentReport(
                author=self.name, kind=self.kind, symbol=symbol,
                stance=Stance.LONG if sig["side"] > 0 else Stance.SHORT, strategy=name,
                summary=f"검증 전략 {name} 신호 발생 (손절거리 {sig['stop_dist']:.4g})",
                evidence={"stop_dist": sig["stop_dist"], "tp_dist": sig["tp_dist"], "trail_dist": sig["trail_dist"],
                          "bar_time": str(sig["bar_time"])},
                confidence=0.6, valid_until=utcnow() + timedelta(hours=1),
            ))
        return out
