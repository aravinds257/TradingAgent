"""Modern short-term BIDIRECTIONAL (LONG + SHORT) trend-following agents.

These agents generate BOTH buy (LONG) and sell-short (SHORT) signals on shorter timeframes
(e.g. 1h / 4h). They are kept separate from the default long-only agents because backtesting
(scripts/compare_short_term.py) showed that high-turnover L/S strategies lose money after fees
on 1h bars across crypto, US, UK, and India. Run them via the dedicated configs in
config/short_term/ if you want to paper-trade or experiment with them independently.

Agents:
  - UTBotADXLSAgent        — UT Bot Alerts (ATR trailing stop) + ADX trend filter, L/S
  - SupertrendFastLSAgent  — Fast Supertrend(7, 2.5) + ADX(14) > 20, L/S
  - QQETrendLSAgent        — QQE smoothed-RSI trailing band trend, L/S
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.models import Fill, Side, Signal, SignalDirection
from src.indicators.technical import add_adx, add_supertrend
from src.strategies.base import BaseStrategyAgent
from src.strategies.tradingview import _atr, _ema, ut_bot_stop


def _rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


class _BidirectionalTrendAgent(BaseStrategyAgent):
    """Base class for L/S agents. Emits CLOSE on reversal so exits never get blocked."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._positions: dict[str, str] = {}  # symbol -> "long" | "short"

    async def on_fill(self, fill: Fill) -> None:
        await super().on_fill(fill)
        current = self._positions.get(fill.symbol)
        if current is None:
            self._positions[fill.symbol] = "long" if fill.side == Side.BUY else "short"
        elif (current == "long" and fill.side == Side.SELL) or \
             (current == "short" and fill.side == Side.BUY):
            self._positions.pop(fill.symbol, None)

    def _emit_direction(self, symbol: str, desired: int, stop: float,
                        confidence: float, meta: dict) -> Signal | None:
        pos = self._positions.get(symbol)
        if pos == "long" and desired != 1:
            return Signal(agent_id=self.agent_id, symbol=symbol,
                          direction=SignalDirection.CLOSE, confidence=1.0,
                          metadata={**meta, "trigger": "reverse_exit"})
        if pos == "short" and desired != -1:
            return Signal(agent_id=self.agent_id, symbol=symbol,
                          direction=SignalDirection.CLOSE, confidence=1.0,
                          metadata={**meta, "trigger": "reverse_exit"})
        if pos is not None or desired == 0:
            return None
        direction = SignalDirection.LONG if desired == 1 else SignalDirection.SHORT
        return Signal(agent_id=self.agent_id, symbol=symbol, direction=direction,
                      stop_loss=float(stop), confidence=float(confidence), metadata=meta)


class UTBotADXLSAgent(_BidirectionalTrendAgent):
    strategy_name = "ut_bot_adx_ls"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.key = float(self.params.get("key", 2.0))
        self.atr_period = int(self.params.get("atr_period", 10))
        self.adx_period = int(self.params.get("adx_period", 14))
        self.adx_min = float(self.params.get("adx_min", 20.0))

    def _min_bars_required(self) -> int:
        return max(self.atr_period, self.adx_period) * 4

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        stop = ut_bot_stop(df, self.key, self.atr_period)
        df = add_adx(df, self.adx_period)
        adx = df[f"adx_{self.adx_period}"].iloc[-1]
        close = float(df["close"].iloc[-1])
        s = float(stop[-1])
        if pd.isna(adx) or np.isnan(s):
            return None
        raw = 1 if close > s else -1
        pos = self._positions.get(symbol)
        meta = {"trailing_stop": s, "adx": round(float(adx), 2)}
        if pos is not None:
            desired = raw if (pos == "long" and raw == 1) or (pos == "short" and raw == -1) else 0
            return self._emit_direction(symbol, desired, s, 1.0, meta)
        if adx <= self.adx_min:
            return None
        return self._emit_direction(symbol, raw, s, min(float(adx) / 50, 1.0), meta)


class SupertrendFastLSAgent(_BidirectionalTrendAgent):
    strategy_name = "supertrend_fast_ls"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.st_period = int(self.params.get("st_period", 7))
        self.st_multiplier = float(self.params.get("st_multiplier", 2.5))
        self.adx_period = int(self.params.get("adx_period", 14))
        self.adx_min = float(self.params.get("adx_min", 20.0))

    def _min_bars_required(self) -> int:
        return max(self.st_period, self.adx_period) * 4

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        df = add_supertrend(df, self.st_period, self.st_multiplier)
        df = add_adx(df, self.adx_period)
        st_dir = int(df["st_dir"].iloc[-1])
        st_line = float(df["st_line"].iloc[-1])
        adx = df[f"adx_{self.adx_period}"].iloc[-1]
        if pd.isna(adx) or np.isnan(st_line):
            return None
        pos = self._positions.get(symbol)
        meta = {"st_line": st_line, "adx": round(float(adx), 2)}
        if pos is not None:
            desired = st_dir if (pos == "long" and st_dir == 1) or (pos == "short" and st_dir == -1) else 0
            return self._emit_direction(symbol, desired, st_line, 1.0, meta)
        if adx <= self.adx_min:
            return None
        return self._emit_direction(symbol, st_dir, st_line, min(float(adx) / 50, 1.0), meta)


class QQETrendLSAgent(_BidirectionalTrendAgent):
    strategy_name = "qqe_trend_ls"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rsi_period = int(self.params.get("rsi_period", 14))
        self.smooth = int(self.params.get("smooth", 5))
        self.multiplier = float(self.params.get("multiplier", 3.0))
        self.atr_stop_multiplier = float(self.params.get("atr_stop_multiplier", 2.5))

    def _min_bars_required(self) -> int:
        return self.rsi_period * 4

    def _compute_signal(self, symbol: str, df: pd.DataFrame) -> Signal | None:
        r = _ema(_rsi(df["close"], self.rsi_period), self.smooth)
        atr_rsi = r.diff().abs()
        dar = _ema(_ema(atr_rsi, self.rsi_period * 2 - 1), self.rsi_period * 2 - 1) * self.multiplier
        rv, dv = r.values, dar.values
        trail = np.full(len(df), 50.0)
        for i in range(1, len(df)):
            if np.isnan(rv[i]) or np.isnan(dv[i]):
                trail[i] = trail[i - 1]
                continue
            prev = trail[i - 1]
            if rv[i] > prev and rv[i - 1] > prev:
                trail[i] = max(prev, rv[i] - dv[i])
            elif rv[i] < prev and rv[i - 1] < prev:
                trail[i] = min(prev, rv[i] + dv[i])
            elif rv[i] > prev:
                trail[i] = rv[i] - dv[i]
            else:
                trail[i] = rv[i] + dv[i]
        if np.isnan(rv[-1]):
            return None
        desired = 1 if rv[-1] > trail[-1] else (-1 if rv[-1] < trail[-1] else 0)
        close = float(df["close"].iloc[-1])
        atr_val = float(_atr(df, 14).iloc[-1])
        stop = close - self.atr_stop_multiplier * atr_val if desired == 1 \
            else close + self.atr_stop_multiplier * atr_val
        meta = {"qqe_rsi": round(float(rv[-1]), 2), "qqe_trail": round(float(trail[-1]), 2)}
        return self._emit_direction(symbol, desired, stop, min(abs(rv[-1] - trail[-1]) / 20, 1.0), meta)
