import numpy as np
import pandas as pd


def synth_bars(days: int = 400, seed: int = 0, freq: str = "1h", start: str = "2024-01-01",
               drift: float = 0.0, vol: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * int(pd.Timedelta("1D") / pd.Timedelta(freq)), freq=freq, tz="UTC")
    r = rng.normal(drift, vol, len(idx))
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100], close[:-1]])
    spread = np.abs(rng.normal(0, vol, len(idx))) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": rng.uniform(100, 1000, len(idx)), "turnover": 0.0}, index=idx)
    df["funding_rate"] = np.where(idx.hour % 8 == 0, 0.0001, 0.0)
    df["open_interest"] = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    return df
