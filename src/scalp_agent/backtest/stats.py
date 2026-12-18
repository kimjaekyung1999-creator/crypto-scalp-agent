"""성과 통계: 샤프, Deflated Sharpe Ratio, 최대 낙폭, 몬테카를로 낙폭 분포."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329
DAYS_PER_YEAR = 365


def daily_returns_from_trades(trades: pd.DataFrame, start, end, col: str = "eq_ret") -> pd.Series:
    """거래 청산일에 자본 대비 수익률을 복리로 반영한 일별 수익률 (보유 중 평가손익은 미반영)."""
    days = pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end).floor("D"), freq="D", tz="UTC")
    if trades.empty:
        return pd.Series(0.0, index=days)
    exit_day = pd.to_datetime(trades["exit_time"], utc=True).dt.floor("D")  # 빈 종목과 합치면 object 형이 될 수 있음
    g = (1 + trades[col]).groupby(exit_day).prod() - 1
    return g.reindex(days, fill_value=0.0)


def sharpe(daily: pd.Series, periods: int = DAYS_PER_YEAR) -> float:
    sd = daily.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return 0.0
    return float(daily.mean() / sd * np.sqrt(periods))


def max_drawdown(equity: np.ndarray | pd.Series) -> float:
    eq = np.asarray(equity, float)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float(np.max(1 - eq / peak))


def equity_curve(daily: pd.Series) -> pd.Series:
    return (1 + daily).cumprod()


def monthly_returns(daily: pd.Series) -> pd.Series:
    return (1 + daily).groupby(daily.index.tz_localize(None).to_period("M")).prod() - 1


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """N번 시도에서 우연히 나올 수 있는 최대 샤프의 기댓값 (Bailey & López de Prado)."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    z = stats.norm.ppf
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * z(1 - 1 / n_trials)
                                    + EULER_GAMMA * z(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(returns: pd.Series | np.ndarray, n_trials: int, trial_sharpes: np.ndarray) -> float:
    """Deflated Sharpe Ratio. 입력 수익률과 trial_sharpes 는 같은 주기(비연환산) 단위.

    DSR = Φ( (SR - SR0) * sqrt(T-1) / sqrt(1 - γ3*SR + (γ4-1)/4 * SR^2) )
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 3 or r.std(ddof=1) == 0:
        return 0.0
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    ts = np.asarray(trial_sharpes, float)
    ts = ts[np.isfinite(ts)]
    var_sr = float(ts.var(ddof=1)) if ts.size > 1 else 0.0
    sr0 = expected_max_sharpe(n_trials, var_sr)
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0:
        return 0.0
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(denom)))


def monte_carlo_drawdown(trade_returns: np.ndarray, n_iter: int = 1000, seed: int = 7) -> dict:
    """거래 순서를 섞어 최대 낙폭 분포 (중앙값, 95% 최악값)."""
    r = np.asarray(trade_returns, float)
    if r.size == 0:
        return {"median": 0.0, "p95": 0.0}
    rng = np.random.default_rng(seed)
    dds = np.empty(n_iter)
    for k in range(n_iter):
        eq = np.cumprod(1 + rng.permutation(r))
        dds[k] = max_drawdown(np.concatenate([[1.0], eq]))
    return {"median": float(np.median(dds)), "p95": float(np.quantile(dds, 0.95))}


def trade_stats(trades: pd.DataFrame, col: str = "eq_ret") -> dict:
    if trades.empty:
        return {"trades": 0, "win_rate": 0.0, "payoff": 0.0, "exp_bp": 0.0}
    r = trades[col]
    wins, losses = r[r > 0], r[r <= 0]
    payoff = (wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else np.nan
    return {"trades": int(len(r)), "win_rate": float((r > 0).mean()), "payoff": float(payoff),
            "exp_bp": float(r.mean() * 1e4)}
