"""1시간봉을 더 긴 봉으로 합친다 (펀딩비는 합, OI 는 마지막 값)."""

from __future__ import annotations

import pandas as pd


def resample_bars(bars: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "turnover" in bars:
        agg["turnover"] = "sum"
    if "funding_rate" in bars:
        agg["funding_rate"] = "sum"
    if "open_interest" in bars:
        agg["open_interest"] = "last"
    return bars.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
