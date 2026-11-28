"""Construct :class:`DataSource` implementations (TradingView-only architecture)."""
from __future__ import annotations

from typing import Literal

from pa_agent.data.base import DataSource

DataSourceKind = Literal["tradingview"]

#: 界面唯一数据源：TradingView。
DATA_SOURCE_CHOICES: tuple[tuple[DataSourceKind, str], ...] = (
    ("tradingview", "TradingView"),
)

DEFAULT_TV_SYMBOL: str = "BTCUSDT"
DEFAULT_TV_EXCHANGE: str = "BINANCE"


def data_source_choices(
    show_ashare: bool | None = None,
) -> tuple[tuple[DataSourceKind, str], ...]:
    """Return UI data source choices (TradingView only)."""
    _ = show_ashare
    return DATA_SOURCE_CHOICES


def default_tradingview_exchange() -> str:
    """Default TradingView exchange id."""
    return DEFAULT_TV_EXCHANGE


def normalize_data_source_kind(kind: str | None) -> DataSourceKind:
    """Coerce any legacy data-source id (e.g. mt5/ashare) to TradingView."""
    _ = kind
    return "tradingview"


def data_source_label(kind: str | None) -> str:
    """Human-readable label for *kind*."""
    _ = kind
    return "TradingView"


def default_symbol_for_kind(kind: str | None) -> str:
    """Default symbol for TradingView."""
    _ = kind
    return DEFAULT_TV_SYMBOL


def create_data_source(kind: str | None = "tradingview") -> DataSource:
    """Instantiate a fresh TradingView data source (not connected)."""
    _ = kind
    from pa_agent.data.tradingview import TradingViewSource

    source = TradingViewSource()
    source.set_exchange(DEFAULT_TV_EXCHANGE)
    return source
