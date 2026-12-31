"""Tests for exchange trading-hours scheduling."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.core.config import load_settings
from src.data.market_hours import (
    is_market_open,
    seconds_until_next_close,
    seconds_until_next_open,
)

ROOT = Path(__file__).resolve().parent.parent


def test_us_open_closed_weekday():
    # Wednesday 2026-01-07 (EST = UTC-5)
    assert is_market_open("America/New_York", "09:30", "16:00",
                          datetime(2026, 1, 7, 15, 0, tzinfo=timezone.utc))   # 10:00 EST
    assert not is_market_open("America/New_York", "09:30", "16:00",
                              datetime(2026, 1, 7, 14, 0, tzinfo=timezone.utc))  # 09:00 EST
    assert not is_market_open("America/New_York", "09:30", "16:00",
                              datetime(2026, 1, 7, 21, 0, tzinfo=timezone.utc))  # 16:00 EST


def test_us_dst_summer():
    # Wednesday 2026-07-08 (EDT = UTC-4)
    assert is_market_open("America/New_York", "09:30", "16:00",
                          datetime(2026, 7, 8, 13, 30, tzinfo=timezone.utc))  # 09:30 EDT
    assert not is_market_open("America/New_York", "09:30", "16:00",
                              datetime(2026, 7, 8, 20, 0, tzinfo=timezone.utc))  # 16:00 EDT


def test_weekend_is_closed_and_skips_to_monday():
    # Saturday 2026-01-10 10:00 UTC -> next LSE open is Monday 2026-01-12 08:00 GMT (46h)
    sat = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)
    assert not is_market_open("Europe/London", "08:00", "16:30", sat)
    assert seconds_until_next_open("Europe/London", "08:00", sat) == pytest.approx(46 * 3600)


def test_seconds_until_next_close_with_buffer():
    # Wednesday 2026-01-07 09:00 UTC = 14:30 IST -> close+5m is 15:35 IST (65 min later)
    now = datetime(2026, 1, 7, 9, 0, tzinfo=timezone.utc)
    assert seconds_until_next_close("Asia/Kolkata", "15:30", buffer_min=5, now=now) == pytest.approx(65 * 60)

    # After close (11:00 UTC = 16:30 IST) -> next day 15:35 IST (23h05m)
    after = datetime(2026, 1, 7, 11, 0, tzinfo=timezone.utc)
    assert seconds_until_next_close("Asia/Kolkata", "15:30", buffer_min=5, now=after) == pytest.approx((23 * 60 + 5) * 60)


@pytest.mark.parametrize("cfg,tz,op,cl", [
    ("config/markets/us_stocks.yaml", "America/New_York", "09:30", "16:00"),
    ("config/markets/india_stocks.yaml", "Asia/Kolkata", "09:15", "15:30"),
    ("config/markets/uk_stocks.yaml", "Europe/London", "08:00", "16:30"),
    ("config/short_term/us_short.yaml", "America/New_York", "09:30", "16:00"),
    ("config/short_term/india_short.yaml", "Asia/Kolkata", "09:15", "15:30"),
    ("config/short_term/uk_short.yaml", "Europe/London", "08:00", "16:30"),
])
def test_stock_configs_have_exchange_hours(cfg, tz, op, cl):
    df = load_settings(ROOT / cfg).data_feed
    assert (df.market_tz, df.market_open, df.market_close) == (tz, op, cl)
