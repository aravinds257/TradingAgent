"""Parity tests: live TradingView agents must make the same decisions as the backtest functions."""

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_tv_indicators as tv  # noqa: E402

from src.core.models import Bar, Fill, Side, SignalDirection  # noqa: E402
from src.strategies import STRATEGY_REGISTRY  # noqa: E402


def random_walk(n=1500, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": 1.0}, index=idx)


async def run_agent(name, df):
    q = asyncio.Queue()
    agent = STRATEGY_REGISTRY[name](agent_id="a", symbols=["X"], signal_queue=q,
                                    params={"max_bars": 10_000})
    pos = []
    for ts, r in df.iterrows():
        await agent.on_bar(Bar(symbol="X", timestamp=ts.to_pydatetime(), open=r.open, high=r.high,
                               low=r.low, close=r.close, volume=1, is_closed=True))
        while not q.empty():
            s = q.get_nowait()
            side = Side.BUY if s.direction == SignalDirection.LONG else Side.SELL
            await agent.on_fill(Fill(order_id="o", agent_id="a", symbol="X", side=side,
                                     quantity=1, price=r.close))
        pos.append(1.0 if "X" in agent._long else 0.0)
    return np.array(pos)


@pytest.mark.asyncio
@pytest.mark.parametrize("name,fn", [
    ("ut_bot", tv.s_ut_bot),
    ("chandelier_exit", tv.s_chandelier),
    ("macd_ema200", tv.s_macd_ema200),
])
async def test_agent_matches_backtest(name, fn):
    df = random_walk()
    live = await run_agent(name, df)
    bt = np.asarray(fn(df), dtype=float)
    start = STRATEGY_REGISTRY[name](agent_id="a", symbols=["X"], signal_queue=asyncio.Queue(),
                                    params={})._min_bars_required()
    # compare after warmup; both must agree bar by bar
    assert bt.sum() > 0 and live.sum() > 0, "no entries to compare"
    agree = (live[start:] == bt[start:]).mean()
    assert agree > 0.97, f"{name}: only {agree:.1%} agreement"
