"""Backtest popular TradingView indicators/strategies vs the current Supertrend regime strategy.

Usage:
    python scripts/compare_tv_indicators.py            # cached data
    python scripts/compare_tv_indicators.py --refresh  # re-download

Markets: crypto 4h (2y, Binance), US top-20 1d (10y), India top-20 1d (10y), all after costs.
All strategies are long-only (shorts were net negative in every earlier test).
"""

from __future__ import annotations

import argparse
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
cs.PERIODS_PER_YEAR.update({"1d": 252})


# ------------------------------------------------------------- TradingView-style indicators
def _cross_state(entry: np.ndarray, exit_: np.ndarray) -> pd.Series:
    pos = np.zeros(len(entry)); p = 0
    for i in range(len(entry)):
        if p == 0 and entry[i]:
            p = 1
        elif p == 1 and exit_[i]:
            p = 0
        pos[i] = p
    return pos


def s_ut_bot(df, key=2.0, atr_period=10):
    """'UT Bot Alerts' (QuantNomad): ATR trailing stop, buy when price crosses above it."""
    a = cs.atr(df, atr_period).values * key
    c = df.close.values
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
    above = c > stop
    return pd.Series(_cross_state(above, ~above), index=df.index)


def s_chandelier(df, n=22, mult=3.0):
    """'Chandelier Exit' (everget): long while close stays above highest-high - 3*ATR."""
    a = cs.atr(df, n)
    long_stop = (df.high.rolling(n).max() - mult * a).values
    short_stop = (df.low.rolling(n).min() + mult * a).values
    c = df.close.values
    d = np.ones(len(c)); ls = long_stop.copy(); ss = short_stop.copy()
    for i in range(1, len(c)):
        ls[i] = max(long_stop[i], ls[i - 1]) if c[i - 1] > ls[i - 1] else long_stop[i]
        ss[i] = min(short_stop[i], ss[i - 1]) if c[i - 1] < ss[i - 1] else short_stop[i]
        d[i] = 1 if c[i] > ss[i - 1] else (-1 if c[i] < ls[i - 1] else d[i - 1])
    return pd.Series((d == 1).astype(float), index=df.index).where(~np.isnan(long_stop), 0)


def s_squeeze(df, n=20, sma=200):
    """'Squeeze Momentum' (LazyBear): enter when momentum turns positive above SMA200, exit when negative."""
    hh, ll = df.high.rolling(n).max(), df.low.rolling(n).min()
    base = df.close - ((hh + ll) / 2 + df.close.rolling(n).mean()) / 2
    x = np.arange(n)
    mom = base.rolling(n).apply(lambda y: np.polyval(np.polyfit(x, y, 1), n - 1), raw=True)
    trend = df.close > df.close.rolling(sma).mean()
    entry = ((mom > 0) & (mom.shift() <= 0) & trend).values
    exit_ = (mom < 0).values
    return pd.Series(_cross_state(entry, exit_), index=df.index)


def s_macd_ema200(df):
    """Classic TradingView 'MACD + 200 EMA': MACD crosses up below zero, price above EMA200."""
    m = cs.ema(df.close, 12) - cs.ema(df.close, 26)
    sig = cs.ema(m, 9)
    entry = ((m > sig) & (m.shift() <= sig.shift()) & (m < 0) & (df.close > cs.ema(df.close, 200))).values
    exit_ = ((m < sig) & (m.shift() >= sig.shift())).values
    return pd.Series(_cross_state(entry, exit_), index=df.index)


def s_rsi2(df, buy=10, sma=200, exit_sma=5):
    """Connors RSI(2) pullback: in an uptrend (close > SMA200) buy RSI(2) < 10, sell close > SMA5."""
    r = cs.rsi(df.close, 2)
    trend = df.close > df.close.rolling(sma).mean()
    entry = ((r < buy) & trend).values
    exit_ = (df.close > df.close.rolling(exit_sma).mean()).values
    return pd.Series(_cross_state(entry, exit_), index=df.index)


def s_supertrend_rsi2(df):
    """Hybrid: hold Supertrend-regime trends, and also buy RSI(2) pullbacks in uptrends."""
    return np.maximum(cs.s_supertrend_regime(df, long_only=True), s_rsi2(df))


STRATS = {
    "buy_hold": cs.s_buy_hold,
    "supertrend+ADX+SMA200 (current)": lambda d: cs.s_supertrend_regime(d, long_only=True),
    "UT Bot (key 2, ATR10)": s_ut_bot,
    "Chandelier Exit (22,3)": s_chandelier,
    "Squeeze Momentum + SMA200": s_squeeze,
    "MACD + EMA200": s_macd_ema200,
    "RSI(2) pullback + SMA200": s_rsi2,
    "Supertrend + RSI(2) hybrid": s_supertrend_rsi2,
}


def table(data: dict[str, pd.DataFrame], tf: str, title: str, since: str | None = None) -> None:
    rows = []
    for name, fn in STRATS.items():
        per = []
        for df in data.values():
            pos = fn(df)
            r = cs.run(df, pos)
            if since:
                r, pos = r[r.index >= since], pos[pos.index >= since]
            per.append(cs.stats(r, pos, tf))
        row = pd.DataFrame(per).mean()
        row["trades"] = sum(p["trades"] for p in per)
        row["sym+"] = sum(p["ret%"] > 0 for p in per)
        row.name = name
        rows.append(row)
    print(f"=== {title} ===")
    print(pd.DataFrame(rows).sort_values("sharpe", ascending=False).to_string())
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:8.2f}")

    # Crypto 4h
    cs.COST = 0.00075 + 0.0002
    crypto = {s: cs.resample(cs.fetch(s, "1h", 730, args.refresh), "4h") for s in cs.SYMBOLS}
    span = next(iter(crypto.values())).index
    table(crypto, "4h", f"Crypto 4h ({span[0].date()} -> {span[-1].date()}), cost 0.095%/side")

    for market, (cfg, cost) in cst.MARKETS.items():
        cs.COST = cost
        data = {}
        for t in load_settings(cfg).symbols:
            df = cst.fetch_yahoo(t, "1d", "10y", args.refresh)
            if df is not None and len(df) > 300:
                data[t] = df
        span = next(iter(data.values())).index
        table(data, "1d", f"{market} 1d ({span[0].date()} -> {span[-1].date()}), cost {cost*100:.2f}%/side")
        since = str((span[-1] - pd.Timedelta(days=730)).date())
        table(data, "1d", f"{market} 1d — last 2 years only (since {since})", since=since)


if __name__ == "__main__":
    main()
