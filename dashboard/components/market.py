"""Sidebar market selector shared by all dashboard pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from src.core.config import Settings
from src.core.markets import ALL_MARKETS, market_db_path, market_settings


@dataclass
class MarketContext:
    key: str
    settings: Settings
    db_path: Path
    currency: str
    name: str


def select_market() -> MarketContext:
    """Render the market picker in the sidebar and persist across page switches & refreshes."""
    keys = list(ALL_MARKETS)
    labels = {k: market_settings(k).general.market_name for k in keys}

    # Resolve persisted selection: URL query param (survives refresh) -> session_state -> default
    param = st.query_params.get("market")
    if isinstance(param, list):
        param = param[0] if param else None
    if param in ALL_MARKETS:
        current = param
    elif st.session_state.get("selected_market") in ALL_MARKETS:
        current = st.session_state["selected_market"]
    else:
        current = keys[0]

    def _on_change() -> None:
        chosen = st.session_state["market_select"]
        st.session_state["selected_market"] = chosen
        st.query_params["market"] = chosen

    st.session_state["selected_market"] = current
    st.session_state["market_select"] = current
    if st.query_params.get("market") != current:
        st.query_params["market"] = current

    key = st.sidebar.selectbox(
        "🌍 Market",
        keys,
        format_func=labels.get,
        key="market_select",
        on_change=_on_change,
    )
    settings = market_settings(key)
    return MarketContext(
        key=key,
        settings=settings,
        db_path=market_db_path(key),
        currency=settings.general.currency_symbol,
        name=settings.general.market_name,
    )
