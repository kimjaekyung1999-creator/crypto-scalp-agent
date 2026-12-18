from __future__ import annotations

import itertools
from typing import ClassVar

import numpy as np
import pandas as pd

from scalp_agent.backtest.engine import Signals
from scalp_agent.backtest.indicators import atr


class Strategy:
    name: ClassVar[str]
    grade_target: ClassVar[str]  # 기획안 목표 등급 (A/B/C)
    evidence: ClassVar[str]
    timeframe: ClassVar[str] = "60"
    param_space: ClassVar[dict[str, list]] = {}

    @classmethod
    def grid(cls) -> list[dict]:
        keys = list(cls.param_space)
        combos = [dict(zip(keys, v, strict=True)) for v in itertools.product(*cls.param_space.values())]
        return [c for c in combos if cls.valid(c)]

    @classmethod
    def valid(cls, params: dict) -> bool:
        return True

    @classmethod
    def signals(cls, bars: pd.DataFrame, **params) -> Signals:
        raise NotImplementedError

    @classmethod
    def latest_signal(cls, bars: pd.DataFrame, **params) -> dict | None:
        """실전용: 마지막 마감 봉에서 신호가 났는지."""
        sig = cls.signals(bars, **params)
        i = len(bars) - 1
        if sig.side[i] == 0:
            return None
        return {"side": int(sig.side[i]), "stop_dist": float(sig.stop_dist[i]),
                "tp_dist": None if np.isnan(sig.tp_dist[i]) else float(sig.tp_dist[i]),
                "trail_dist": None if np.isnan(sig.trail_dist[i]) else float(sig.trail_dist[i]),
                "bar_time": bars.index[i]}


def day_positions(index: pd.DatetimeIndex):
    """각 봉의 날짜, 그날 첫 봉 여부, 다음 날 첫 봉의 위치(-1 = 없음)."""
    day = index.floor("D")
    day_codes, uniq = pd.factorize(day)
    first_pos = np.full(len(uniq), -1, dtype=np.int64)
    for p in range(len(index) - 1, -1, -1):
        first_pos[day_codes[p]] = p
    next_day_first = np.full(len(index), -1, dtype=np.int64)
    nxt = np.append(first_pos[1:], -1)
    next_day_first[:] = nxt[day_codes]
    return day, day_codes, next_day_first


def map_daily(daily: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    return daily.reindex(index.floor("D")).to_numpy(float)


def high_vol(bars: pd.DataFrame, lookback: int = 720) -> np.ndarray:
    """비용 필터: ATR/가격이 최근 lookback 봉(1시간봉 기준 30일) 중앙값보다 클 때만 True.

    수수료·슬리피지는 고정 bp 라서, 기대 움직임이 큰 구간에서만 거래하면 비용 비중이 줄어든다.
    """
    ap = atr(bars) / bars["close"]
    med = ap.rolling(lookback, min_periods=lookback // 2).median()
    return (ap > med).to_numpy()
