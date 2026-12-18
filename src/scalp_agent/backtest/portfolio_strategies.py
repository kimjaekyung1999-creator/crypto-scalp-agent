"""일 단위 포트폴리오 전략 후보 (엣지 탐색 2026-12-18, 사전 등록한 파라미터 범위).

모두 t일 종가까지의 정보만 쓴다. 가중치 합 |W| <= 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalp_agent.backtest.portfolio import Panel, WeightStrategy


def _hold(w: pd.DataFrame, rebalance: int) -> pd.DataFrame:
    """rebalance 일마다만 가중치를 바꾸고 그 사이는 유지 (회전율·비용 절감)."""
    if rebalance <= 1:
        return w
    mask = np.arange(len(w)) % rebalance == 0
    return w.where(pd.Series(mask, index=w.index), np.nan).ffill().fillna(0.0)


def _normalize(w: pd.DataFrame) -> pd.DataFrame:
    gross = w.abs().sum(axis=1).replace(0, np.nan)
    return w.div(gross, axis=0).fillna(0.0)


def tsmom(p: Panel, lookback: int, vol_scale: bool, long_only: bool, rebalance: int) -> pd.DataFrame:
    """시계열 모멘텀: N일 수익률 부호 방향으로 보유. vol_scale 이면 변동성 역가중."""
    sig = np.sign(p.close / p.close.shift(lookback) - 1)
    if long_only:
        sig = sig.clip(lower=0)
    if vol_scale:
        vol = p.ret.rolling(30, min_periods=20).std()
        sig = sig / vol
    return _hold(_normalize(sig.fillna(0.0)), rebalance)


def _rank_long_short(score: pd.DataFrame, k: int, long_high: bool) -> pd.DataFrame:
    r = score.rank(axis=1, ascending=not long_high)  # 1 = 매수 쪽 1등
    n = score.notna().sum(axis=1)
    longs = (r <= k)
    shorts = r.gt(n - k, axis=0) & score.notna()
    ok = n >= 2 * k
    w = longs.astype(float) - shorts.astype(float)
    w = w.mul(ok.astype(float), axis=0)
    return w / (2 * k)


def xsmom(p: Panel, lookback: int, k: int, rebalance: int) -> pd.DataFrame:
    """횡단면 모멘텀: N일 수익률 상위 k 매수, 하위 k 매도 (달러 중립)."""
    score = p.close / p.close.shift(lookback) - 1
    return _hold(_rank_long_short(score, k, long_high=True), rebalance)


def carry(p: Panel, days: int, k: int, rebalance: int) -> pd.DataFrame:
    """펀딩 캐리: 최근 펀딩비가 낮은 k 매수, 높은 k 매도 (펀딩 차이 수취 + 쏠림 역행)."""
    f = p.funding.where(p.close.notna()).rolling(days, min_periods=days).mean()
    return _hold(_rank_long_short(f, k, long_high=False), rebalance)


def funding_arb(p: Panel, days: int, threshold: float, rebalance: int) -> pd.DataFrame:
    """펀딩비 차익: 최근 days일 평균 일 펀딩이 threshold 초과인 종목을 현물 매수 + 선물 매도, 동일 비중."""
    f = p.funding.rolling(days, min_periods=days).mean()
    ok = (f > threshold) & p.spot_ret.notna() if p.spot_ret is not None else f > threshold
    return _hold(_normalize(ok.astype(float)), rebalance)


STRATEGIES = [
    WeightStrategy("tsmom_daily", "B", "시계열 모멘텀 (Moskowitz·Ooi·Pedersen 2012; 암호화폐 적용 연구 다수)",
                   {"lookback": [10, 20, 30, 60, 90], "vol_scale": [False, True], "long_only": [False, True],
                    "rebalance": [1, 7]}, lambda p, q: tsmom(p, **q)),
    WeightStrategy("xsmom_daily", "B", "횡단면 모멘텀 (Liu·Tsyvinski·Wu 2022, Common Risk Factors in Cryptocurrency)",
                   {"lookback": [7, 14, 30, 60], "k": [2, 3], "rebalance": [1, 7]}, lambda p, q: xsmom(p, **q)),
    WeightStrategy("funding_carry", "B", "선물 펀딩 캐리 (캐리 팩터; 펀딩 쏠림 역행)",
                   {"days": [1, 3, 7, 14], "k": [2, 3], "rebalance": [1, 7]}, lambda p, q: carry(p, **q)),
    WeightStrategy("funding_arb", "B", "현물-선물 펀딩비 차익 (방향성 엣지 불필요)",
                   {"days": [3, 7, 14], "threshold": [0.0, 0.0001, 0.0003], "rebalance": [1, 7]},
                   lambda p, q: funding_arb(p, **q), asset="basis_arb"),
]
