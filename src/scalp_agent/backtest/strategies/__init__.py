"""전략 모듈. 백테스트와 실전 실행 엔진이 같은 신호 함수를 쓴다."""

from scalp_agent.backtest.strategies.base import Strategy
from scalp_agent.backtest.strategies.extreme_move import ExtremeMove
from scalp_agent.backtest.strategies.intraday_momentum import IntradayMomentum
from scalp_agent.backtest.strategies.mean_reversion import MeanReversion
from scalp_agent.backtest.strategies.trend_ema import TrendEMA
from scalp_agent.backtest.strategies.vol_breakout import VolBreakout

REGISTRY: dict[str, type[Strategy]] = {
    s.name: s for s in (VolBreakout, TrendEMA, IntradayMomentum, ExtremeMove, MeanReversion)
}

__all__ = ["REGISTRY", "Strategy"]
