"""TradingView-style trend strategies (long-only), ported 1:1 from scripts/compare_tv_indicators.py.

- UTBotAgent          — "UT Bot Alerts" (QuantNomad): ATR trailing stop. Default for US stocks.
- ChandelierExitAgent — "Chandelier Exit" (everget). Default for India stocks.
- MACDEma200Agent     — classic "MACD + 200 EMA". Default for crypto (4h).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.models import Fill, Side, Signal, SignalDirection
from src.strategies.base import BaseStrategyAgent


# ----------------------------------------------------------------------------- helpers
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def ut_bot_stop(df: pd.DataFrame, key: float = 2.0, atr_period: int = 10) -> np.ndarray:
    """UT Bot ATR trailing stop line."""
    a = _atr(df, atr_period).values * key
    c = df["close"].values
    stop = np.zeros(len(c))
    for i in range(1, len(c)):
        prev = stop[i - 1]
        if c[i] > prev and c[i - 1] > prev:
            stop[i] = max(prev, c[i] - a[i])
        elif c[i] < prev and c[i - 1] < prev:
            stop[i] = min(prev, c[i] + a[i])
        elif c[i] > prev:
            stop[i] = c[i] - a[i]
        else:
            stop[i] = c[i] + a[i]
    return stop


def chandelier(df: pd.DataFrame, n: int = 22, mult: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Chandelier Exit: returns (direction +1/-1, trailing long stop)."""
    a = _atr(df, n)
    long_stop = (df["high"].rolling(n).max() - mult * a).values
    short_stop = (df["low"].rolling(n).min() + mult * a).values
    c = df["close"].values
    d = np.ones(len(c))
    ls, ss = long_stop.copy(), short_stop.copy()
    for i in range(1, len(c)):
        ls[i] = max(long_stop[i], ls[i - 1]) if c[i - 1] > ls[i - 1] else long_stop[i]
        ss[i] = min(short_stop[i], ss[i - 1]) if c[i - 1] < ss[i - 1] else short_stop[i]
        d[i] = 1 if c[i] > ss[i - 1] else (-1 if c[i] < ls[i - 1] else d[i - 1])
    return d, ls


# ------------------------------------------------------------------------ base class
class _LongOnlyTrendAgent(BaseStrategyAgent):
    """Tracks its own open positions from fills (incl. stop-loss exits) and emits LONG / CLOSE."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._long: set[str] = set()

    async def on_fill(self, fill: Fill) -> None:
        await super().on_fill(fill)
        if fill.side == Side.BUY:
            self._long.add(fill.symbol)
        else:
            self._long.discard(fill.symbol)

    def _long_signal(self, symbol, stop, confidence, meta) -> Signal:
        return Signal(agent_id=self.agent_id, symbol=symbol, direction=SignalDirection.LONG,
                      stop_loss=float(stop), confidence=float(confidence), metadata=meta)

    def _close_signal(self, symbol, meta) -> Signal:
        return Signal(agent_id=self.agent_id, symbol=symbol, direction=SignalDirection.CLOSE,
                      confidence=1.0, metadata=meta)


# -------------------------------------------------------------------------- strategies
class UTBotAgent(_LongOnlyTrendAgent):
    strategy_name = "ut_bot"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.key = float(self.params.get("key", 2.0))
        self.atr_period = int(self.params.get("atr_period", 10))

    def _min_bars_required(self) -> int:
        return self.atr_period * 5

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        stop = ut_bot_stop(df, self.key, self.atr_period)
        close = float(df["close"].iloc[-1])
        s = float(stop[-1])
        meta = {"trailing_stop": s, "trigger": "ut_bot"}
        if symbol in self._long:
            return self._close_signal(symbol, meta) if close < s else None
        if close > s:
            return self._long_signal(symbol, s, 1.0, meta)
        return None


class ChandelierExitAgent(_LongOnlyTrendAgent):
    strategy_name = "chandelier_exit"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.period = int(self.params.get("period", 22))
        self.multiplier = float(self.params.get("multiplier", 3.0))

    def _min_bars_required(self) -> int:
        return self.period * 3

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        d, long_stop = chandelier(df, self.period, self.multiplier)
        if np.isnan(long_stop[-1]):
            return None
        meta = {"long_stop": float(long_stop[-1]), "trigger": "chandelier"}
        if symbol in self._long:
            return self._close_signal(symbol, meta) if d[-1] == -1 else None
        if d[-1] == 1:
            return self._long_signal(symbol, long_stop[-1], 1.0, meta)
        return None


class MACDEma200Agent(_LongOnlyTrendAgent):
    strategy_name = "macd_ema200"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fast = int(self.params.get("fast", 12))
        self.slow = int(self.params.get("slow", 26))
        self.signal_period = int(self.params.get("signal", 9))
        self.trend_ema = int(self.params.get("trend_ema", 200))
        self.atr_stop_multiplier = float(self.params.get("atr_stop_multiplier", 3.0))

    def _min_bars_required(self) -> int:
        return self.trend_ema + 10

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        close = df["close"]
        macd = _ema(close, self.fast) - _ema(close, self.slow)
        sig = _ema(macd, self.signal_period)
        trend = _ema(close, self.trend_ema)
        m0, m1, s0, s1 = macd.iloc[-1], macd.iloc[-2], sig.iloc[-1], sig.iloc[-2]
        meta = {"macd": float(m0), "signal": float(s0), "ema": float(trend.iloc[-1])}

        if symbol in self._long:
            if m0 < s0 and m1 >= s1:
                return self._close_signal(symbol, {**meta, "trigger": "macd_cross_down"})
            return None
        if m0 > s0 and m1 <= s1 and m0 < 0 and close.iloc[-1] > trend.iloc[-1]:
            # Protective stop (also used for position sizing); normal exit is the MACD cross-down
            stop = close.iloc[-1] - self.atr_stop_multiplier * _atr(df, 14).iloc[-1]
            return self._long_signal(symbol, stop, 1.0, {**meta, "trigger": "macd_cross_up"})
        return None
