"""Load independently reviewed crop attributes without editing the settlement archive."""

import json
from pathlib import Path
import re

from .item_priors import ItemKey


Cell = tuple[str, int, int]


def _cell(row: dict) -> Cell | None:
    stamp, r, c = row.get('stamp'), row.get('row'), row.get('col')
    if (isinstance(stamp, str) and re.fullmatch(r'[0-9]{8}_[0-9]{6}', stamp)
            and type(r) is int and 0 <= r < 10 and type(c) is int and 0 <= c < 12):
        return stamp, r, c
    return None


def _label(row: dict, catalog: set[ItemKey]) -> ItemKey | None:
    grade, category, price = row.get('human_grade'), row.get('human_category'), row.get('human_price')
    w, h = row.get('width'), row.get('height')
    if (row.get('gold_role') == 'regression_only' or not isinstance(grade, str) or not isinstance(category, str)
            or any(type(value) is not int or value <= 0 for value in (w, h, price))):
        return None
    key = grade, category, w, h, price
    if key in catalog or (grade, category, h, w, price) in catalog:
        return key
    return None


def load_reviewed_crop_labels(data_dir: Path) -> dict[Cell, ItemKey | None]:
    """Use dated reviews in order, then the current file. None keeps a reviewed cell out of exact-label inputs."""
    directory = data_dir / 'review'
    paths = sorted(directory.glob('recognition_labels_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].jsonl'))
    current = directory / 'recognition_labels.jsonl'
    if current.is_file():
        paths.append(current)
    if not paths:
        return {}
    from .valuation import load_catalog

    catalog = {(item.grade, item.category, item.width, item.height, item.price) for item in load_catalog()}
    labels: dict[Cell, ItemKey | None] = {}
    for path in paths:
        with path.open(encoding='utf-8-sig') as stream:
            file_labels: dict[Cell, ItemKey | None] = {}
            conflicts: set[Cell] = set()
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{number}: invalid reviewed label JSON') from exc
                if not isinstance(row, dict) or (cell := _cell(row)) is None:
                    continue
                source = row.get('evidence')
                label = _label(row, catalog) if isinstance(source, str) and source.strip() else None
                if cell in file_labels and label != file_labels[cell]:
                    conflicts.add(cell)
                file_labels[cell] = None if cell in conflicts else label
            labels.update(file_labels)
    return labels
