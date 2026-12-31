"""Unit and parity tests for the short-term bidirectional (LONG + SHORT) agents."""

import asyncio
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_short_term as st  # noqa: E402

from src.core.config import load_settings  # noqa: E402
from src.core.models import Bar, Fill, Side, SignalDirection  # noqa: E402
from src.strategies import STRATEGY_REGISTRY  # noqa: E402


def make_wave_df(n=400, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8 * np.pi, n)
    close = 100 + 15 * np.sin(t) + np.cumsum(rng.normal(0, 0.4, n))
    high = close + np.abs(rng.normal(0.5, 0.3, n))
    low = close - np.abs(rng.normal(0.5, 0.3, n))
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": 100.0}, index=idx)


async def run_ls_agent(name, df):
    q = asyncio.Queue()
    agent = STRATEGY_REGISTRY[name](agent_id="ls", symbols=["X"], signal_queue=q,
                                    params={"max_bars": 5000})
    dirs_seen = set()
    for ts, r in df.iterrows():
        await agent.on_bar(Bar(symbol="X", timestamp=ts.to_pydatetime(), open=r.open, high=r.high,
                               low=r.low, close=r.close, volume=100.0, is_closed=True))
        while not q.empty():
            s = q.get_nowait()
            dirs_seen.add(s.direction)
            if s.direction == SignalDirection.LONG:
                side = Side.BUY
            elif s.direction == SignalDirection.SHORT:
                side = Side.SELL
            else:
                pos = agent._positions.get("X")
                side = Side.SELL if pos == "long" else Side.BUY
            await agent.on_fill(Fill(order_id="o", agent_id="ls", symbol="X", side=side,
                                     quantity=1.0, price=r.close))
    return dirs_seen


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ut_bot_adx_ls", "supertrend_fast_ls", "qqe_trend_ls"])
async def test_ls_agent_generates_long_short_and_close(name):
    df = make_wave_df()
    dirs = await run_ls_agent(name, df)
    assert SignalDirection.LONG in dirs, f"{name} never went LONG"
    assert SignalDirection.SHORT in dirs, f"{name} never went SHORT"
    assert SignalDirection.CLOSE in dirs, f"{name} never emitted CLOSE"


@pytest.mark.parametrize("cfg", [
    "config/short_term/crypto_short.yaml",
    "config/short_term/us_short.yaml",
    "config/short_term/uk_short.yaml",
    "config/short_term/india_short.yaml",
])
def test_short_term_configs_load(cfg):
    s = load_settings(Path(__file__).resolve().parent.parent / cfg)
    enabled = [k for k, v in s.strategies.items() if v.enabled]
    assert len(enabled) == 2
    assert all(k in STRATEGY_REGISTRY for k in enabled)
