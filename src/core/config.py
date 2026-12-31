"""Load and validate settings.yaml into typed Python objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class ExchangeConfig(BaseModel):
    name: str = "binance"          # any ccxt exchange id, or "yahoo" for stocks
    sandbox: bool = True
    api_key: str = ""
    api_secret: str = ""
    rate_limit_per_min: int = 1100
    timeout_ms: int = 30000
    fee_pct: float = 0.075         # paper-broker cost per side, in percent


class DataFeedConfig(BaseModel):
    timeframe: str = "1h"
    warmup_bars: int = 200
    poll_interval_sec: int = 60    # used by the polling feed (always used for yahoo)
    market_tz: str | None = None   # IANA timezone, e.g. "America/New_York" (None = 24/7)
    market_open: str | None = None  # local HH:MM, e.g. "09:30"
    market_close: str | None = None  # local HH:MM, e.g. "16:00"
    close_buffer_min: int = 5      # minutes after close before fetching the completed daily bar


class RiskConfig(BaseModel):
    max_daily_drawdown_pct: float = 3.0
    max_total_drawdown_pct: float = 8.0
    max_position_concentration_pct: float = 25.0
    max_risk_per_trade_pct: float = 1.0
    max_open_positions: int = 12
    max_agent_drawdown_pct: float = 6.0  # per-agent circuit breaker (blocks new entries only)


class GeneralConfig(BaseModel):
    market_name: str = "Crypto"
    mode: str = "paper"
    initial_capital: float = 100000.0
    base_currency: str = "USDT"
    currency_symbol: str = "$"
    allow_fractional: bool = True  # False -> order quantities are rounded down to whole units
    log_level: str = "INFO"
    data_dir: str = "data"
    db_path: str = "data/trading_system.db"


class DashboardConfig(BaseModel):
    refresh_interval_sec: int = 5
    port: int = 8501


class StrategyParams(BaseModel):
    """Generic strategy parameters — each strategy reads its own keys."""
    enabled: bool = True
    capital_pct: float = 0.167
    timeframe: str | None = None   # Optional override; defaults to data_feed.timeframe
    # All other params stored as extra fields
    model_config = {"extra": "allow"}


class Settings(BaseModel):
    general: GeneralConfig = GeneralConfig()
    symbols: list[str] = ["BTC/USDT", "ETH/USDT"]
    exchange: ExchangeConfig = ExchangeConfig()
    data_feed: DataFeedConfig = DataFeedConfig()
    strategies: dict[str, StrategyParams] = {}
    risk: RiskConfig = RiskConfig()
    dashboard: DashboardConfig = DashboardConfig()


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from YAML file. Falls back to defaults if file not found."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
    else:
        config_path = Path(config_path)

    if config_path.exists():
        with open(config_path) as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return Settings(**raw)

    return Settings()
