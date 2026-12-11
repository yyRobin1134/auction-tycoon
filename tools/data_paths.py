"""Locate optional local Auction Tycoon data."""

import json
import math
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


RICH_TIER_MIN_VALUE = 1_000_000


def is_rich_tier_settlement(row: dict) -> bool:
    """Accept only finite, numeric rich-tier settlement values (not booleans)."""
    value = row.get('blind_box_value')
    return type(value) in (int, float) and math.isfinite(value) and value >= RICH_TIER_MIN_VALUE


def reconciled_settlements(data_dir: Path, *, include_low_value: bool = False) -> tuple[dict[str, dict] | None, dict[str, int]]:
    """Return latest zero-residual rows, defaulting to the rich-tier analysis cohort."""
    path = data_dir / 'settlements' / 'dataset.jsonl'
    counts = {'reconciled_total': 0, 'rich_tier': 0, 'excluded_low_value': 0, 'excluded_invalid_value': 0}
    if not path.is_file():
        return None, counts
    latest = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            stamp = row.get('stamp') or Path(row.get('match_file') or '').stem
            if stamp:
                latest[stamp] = row
    records = {}
    for stamp, row in latest.items():
        if not row.get('reconciled') or row.get('residual') != 0:
            continue
        counts['reconciled_total'] += 1
        if is_rich_tier_settlement(row):
            records[stamp] = row
            counts['rich_tier'] += 1
        else:
            value = row.get('blind_box_value')
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            counts['excluded_low_value' if valid else 'excluded_invalid_value'] += 1
            if valid and include_low_value:
                records[stamp] = row
    return records, counts


def match_value_exclusions(data_dir: Path) -> dict[str, int]:
    """Count low or invalid recorded match values independently of the settlement index."""
    counts = {'match_files_low_value': 0, 'match_files_invalid_value': 0}
    for path in (data_dir / 'matches').glob('*.json'):
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
            settlement = row.get('settlement') or {}
            value = settlement.get('blind_box_value')
        except (OSError, ValueError, AttributeError):
            continue
        if not is_rich_tier_settlement(settlement):
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            counts['match_files_low_value' if valid else 'match_files_invalid_value'] += 1
    return counts
