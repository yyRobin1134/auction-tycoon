"""Locate optional local Auction Tycoon data."""

import os
from pathlib import Path


def configured_data_path(*parts: str) -> Path | None:
    """Return a path under the data directory explicitly configured by the user."""
    data_dir = os.environ.get('AUCTION_TYCOON_DATA_DIR')
    return Path(data_dir).expanduser().joinpath(*parts) if data_dir else None


def default_data_dir() -> Path:
    """Use the configured directory or the sibling OneDragon checkout."""
    return configured_data_path() or (
        Path(__file__).resolve().parents[2] / 'auto' / 'plugin_data' / 'auction_tycoon'
    )
