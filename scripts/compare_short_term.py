"""Backtest modern short-term BIDIRECTIONAL (LONG + SHORT) trend strategies.

Usage:
    python scripts/compare_short_term.py

Tests popular TradingView/quant short-term trend indicators that generate both BUY (long)
and SELL (short) signals, net of realistic fees/slippage per market.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compare_stocks as cst  # noqa: E402
import compare_strategies as cs  # noqa: E402
from src.core.config import load_settings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
cs.PERIODS_PER_YEAR.update({"15m": 35040, "1h": 1638, "4h": 2190, "1d": 252})


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda y: np.dot(y, w) / w.sum(), raw=True)


def hma(s: pd.Series, n: int = 21) -> pd.Series:
    """Hull Moving Average: low-lag trend line."""
    half = max(n // 2, 1)
    sqrt_n = max(int(np.sqrt(n)), 1)
    return wma(2 * wma(s, half) - wma(s, n), sqrt_n)


def s_hma_adx(df: pd.DataFrame, period: int = 21, adx_min: float = 20.0) -> pd.Series:
    """HMA slope direction (long if rising, short if falling), filtered by ADX > adx_min."""
    h = hma(df["close"], period).values
    ax = cs.adx(df, 14).values
    pos = np.zeros(len(df))
    p = 0
    for i in range(2, len(df)):
        if np.isnan(h[i]) or np.isnan(h[i - 1]) or np.isnan(ax[i]):
            continue
        rising = h[i] > h[i - 1]
        falling = h[i] < h[i - 1]
        if p == 1 and falling:
            p = 0
        elif p == -1 and rising:
            p = 0
        if p == 0 and ax[i] > adx_min:
            p = 1 if rising else (-1 if falling else 0)
        pos[i] = p
    return pd.Series(pos, index=df.index)


def s_ssl_channel(df: pd.DataFrame, period: int = 10, adx_min: float = 18.0) -> pd.Series:
    """SSL Channel (popular TradingView trend indicator): close vs SMA(high/low)."""
    hi = df["high"].rolling(period).mean().values
    lo = df["low"].rolling(period).mean().values
    c = df["close"].values
    ax = cs.adx(df, 14).values
    hlv = np.zeros(len(df))
    for i in range(1, len(df)):
        if c[i] > hi[i]:
            hlv[i] = 1
        elif c[i] < lo[i]:
            hlv[i] = -1
        else:
            hlv[i] = hlv[i - 1]
    pos = np.zeros(len(df))
    p = 0
    for i in range(1, len(df)):
        if p == 1 and hlv[i] == -1:
            p = 0
        elif p == -1 and hlv[i] == 1:
            p = 0
        if p == 0 and not np.isnan(ax[i]) and ax[i] > adx_min and hlv[i] != 0:
            p = hlv[i]
        pos[i] = p
    return pd.Series(pos, index=df.index)


def s_ut_bot_both(df: pd.DataFrame, key: float = 2.0, atr_period: int = 10) -> pd.Series:
    """Bidirectional UT Bot Alerts: long above trailing stop, short below."""
    a = cs.atr(df, atr_period).values * key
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
    return pd.Series(np.where(c > stop, 1.0, -1.0), index=df.index)


def s_ut_bot_adx(df: pd.DataFrame, key: float = 2.0, atr_period: int = 10, adx_min: float = 20.0) -> pd.Series:
    """Bidirectional UT Bot filtered by ADX > adx_min to avoid choppy whipsaws."""
    raw = s_ut_bot_both(df, key, atr_period).values
    ax = cs.adx(df, 14).values
    pos = np.zeros(len(df))
    p = 0
    for i in range(1, len(df)):
        if p != 0 and raw[i] != p:
            p = 0
        if p == 0 and not np.isnan(ax[i]) and ax[i] > adx_min:
            p = raw[i]
        pos[i] = p
    return pd.Series(pos, index=df.index)


def s_ema_ribbon(df: pd.DataFrame, fast: int = 8, mid: int = 21, slow: int = 55) -> pd.Series:
    """EMA Ribbon (8/21/55): long when fully stacked bullish, short when stacked bearish."""
    f, m, s = cs.ema(df["close"], fast), cs.ema(df["close"], mid), cs.ema(df["close"], slow)
    long_ = (f > m) & (m > s) & (df["close"] > f)
    short_ = (f < m) & (m < s) & (df["close"] < f)
    return long_.astype(float) - short_.astype(float)


def s_supertrend_fast(df: pd.DataFrame, n: int = 7, mult: float = 2.5, adx_min: float = 20.0) -> pd.Series:
    """Fast bidirectional Supertrend(7, 2.5) + ADX > 20."""
    d = cs.supertrend(df, n, mult).values
    ax = cs.adx(df, 14).values
    pos = np.zeros(len(df))
    p = 0
    for i in range(1, len(df)):
        if p != 0 and d[i] != p:
            p = 0
        if p == 0 and not np.isnan(ax[i]) and ax[i] > adx_min:
            p = d[i]
        pos[i] = p
    return pd.Series(pos, index=df.index)


def s_qqe_proxy(df: pd.DataFrame, rsi_period: int = 14, smooth: int = 5, mult: float = 3.0) -> pd.Series:
    """QQE-style smoothed RSI crossover trend (popular modern TradingView momentum/trend)."""
    r = cs.ema(cs.rsi(df["close"], rsi_period), smooth)
    atr_rsi = r.diff().abs()
    dar = cs.ema(cs.ema(atr_rsi, rsi_period * 2 - 1), rsi_period * 2 - 1) * mult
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
    return pd.Series(np.where(rv > trail, 1.0, np.where(rv < trail, -1.0, 0.0)), index=df.index)


STRATS = {
    "HMA(21)+ADX>20 (L/S)": s_hma_adx,
    "SSL Channel(10)+ADX>18 (L/S)": s_ssl_channel,
    "UT Bot(2,10) (L/S)": s_ut_bot_both,
    "UT Bot(2,10)+ADX>20 (L/S)": s_ut_bot_adx,
    "EMA Ribbon 8/21/55 (L/S)": s_ema_ribbon,
    "Supertrend(7,2.5)+ADX>20 (L/S)": s_supertrend_fast,
    "QQE smoothed RSI (L/S)": s_qqe_proxy,
}


def run_table(data: dict[str, pd.DataFrame], tf: str, title: str, cost: float) -> None:
    cs.COST = cost
    rows = []
    for name, fn in STRATS.items():
        per = []
        for df in data.values():
            pos = fn(df)
            per.append(cs.stats(cs.run(df, pos), pos, tf))
        row = pd.DataFrame(per).mean()
        row["trades"] = sum(p["trades"] for p in per)
        row["sym+"] = sum(p["ret%"] > 0 for p in per)
        row.name = name
        rows.append(row)
    print(f"=== {title} (cost {cost*100:.3f}%/side) ===")
    print(pd.DataFrame(rows).sort_values("sharpe", ascending=False).to_string())
    print()


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:8.2f}")

    # Crypto 4h (2y cached)
    crypto_4h = {s: cs.resample(cs.fetch(s, "1h", 730, False), "4h") for s in cs.SYMBOLS}
    run_table(crypto_4h, "4h", "Crypto 4h (2y)", 0.00095)

    # Crypto 1h (2y cached)
    crypto_1h = {s: cs.fetch(s, "1h", 730, False) for s in cs.SYMBOLS}
    run_table(crypto_1h, "1h", "Crypto 1h (2y)", 0.00095)

    # Stocks 1h (US, UK, India) — use 10 symbols per market for speed if missing cache
    for market, (cfg, cost) in cst.MARKETS.items():
        data = {}
        for t in load_settings(cfg).symbols:
            df = cst.fetch_yahoo(t, "1h", "730d", False)
            if df is not None and len(df) > 200:
                data[t] = df
        if data:
            run_table(data, "1h", f"{market} 1h (730d, {len(data)} stocks)", cost)


if __name__ == "__main__":
    main()
