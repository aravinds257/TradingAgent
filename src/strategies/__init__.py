"""Strategy agent registry — maps names to classes for dynamic loading."""

from src.strategies.base import BaseStrategyAgent
from src.strategies.bollinger_mean_reversion import BollingerMeanReversionAgent
from src.strategies.ma_crossover import MACrossoverAgent
from src.strategies.macd_squeeze import MACDSqueezeAgent
from src.strategies.momentum_breakout import MomentumBreakoutAgent
from src.strategies.pairs_trading import PairsTradingAgent
from src.strategies.rsi_divergence import RSIDivergenceAgent
from src.strategies.short_term import QQETrendLSAgent, SupertrendFastLSAgent, UTBotADXLSAgent
from src.strategies.supertrend_regime import SupertrendRegimeAgent
from src.strategies.tradingview import ChandelierExitAgent, MACDEma200Agent, UTBotAgent

STRATEGY_REGISTRY: dict[str, type[BaseStrategyAgent]] = {
    "ma_crossover": MACrossoverAgent,
    "rsi_divergence": RSIDivergenceAgent,
    "bollinger_mean_reversion": BollingerMeanReversionAgent,
    "momentum_breakout": MomentumBreakoutAgent,
    "macd_squeeze": MACDSqueezeAgent,
    "pairs_trading": PairsTradingAgent,
    "supertrend_regime": SupertrendRegimeAgent,
    "ut_bot": UTBotAgent,
    "chandelier_exit": ChandelierExitAgent,
    "macd_ema200": MACDEma200Agent,
    "ut_bot_adx_ls": UTBotADXLSAgent,
    "supertrend_fast_ls": SupertrendFastLSAgent,
    "qqe_trend_ls": QQETrendLSAgent,
}
