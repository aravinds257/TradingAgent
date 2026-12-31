"""Exchange trading-hours helpers (timezone- and DST-aware via stdlib zoneinfo)."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


def _parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":")
    return time(int(hh), int(mm))


def is_market_open(
    tz_name: str,
    open_hhmm: str,
    close_hhmm: str,
    now: datetime | None = None,
) -> bool:
    """Return True if now falls within [open, close) on a weekday in the exchange timezone."""
    tz = ZoneInfo(tz_name)
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    if local.weekday() >= 5:  # Saturday / Sunday
        return False
    return _parse_hhmm(open_hhmm) <= local.time() < _parse_hhmm(close_hhmm)


def seconds_until_next_open(
    tz_name: str,
    open_hhmm: str,
    now: datetime | None = None,
) -> float:
    """Seconds until the next weekday market open in the exchange timezone."""
    tz = ZoneInfo(tz_name)
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    open_t = _parse_hhmm(open_hhmm)
    candidate = local.replace(hour=open_t.hour, minute=open_t.minute, second=0, microsecond=0)
    if candidate <= local:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return max((candidate - local).total_seconds(), 1.0)


def seconds_until_next_close(
    tz_name: str,
    close_hhmm: str,
    buffer_min: int = 5,
    now: datetime | None = None,
) -> float:
    """Seconds until the next weekday market close + buffer minutes (for daily bar checks)."""
    tz = ZoneInfo(tz_name)
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    close_t = _parse_hhmm(close_hhmm)
    candidate = local.replace(
        hour=close_t.hour, minute=close_t.minute, second=0, microsecond=0
    ) + timedelta(minutes=buffer_min)
    if candidate <= local:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return max((candidate - local).total_seconds(), 1.0)
