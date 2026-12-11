from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType


ItemKey = tuple[str, str, int, int, int]
ITEM_PRIOR_ALPHA = 3.0


@dataclass(frozen=True, eq=False)
class ItemPriors:
    """An immutable set of exact-orientation item counts for one training fold."""
    counts: Mapping[ItemKey, int]

    def weight(self, grade: str, category: str, width: int, height: int, price: int) -> float:
        return ITEM_PRIOR_ALPHA + self.counts.get((grade, category, width, height, price), 0)


def counted_item_key(item: dict) -> ItemKey | None:
    if (item.get('ambiguous') or not item.get('category') or not item.get('price')
            or not item.get('width') or not item.get('height')):
        return None
    return item['grade'], item['category'], item['width'], item['height'], item['price']


def count_items(settlements: Iterable[dict]) -> ItemPriors:
    counts: Counter[ItemKey] = Counter()
    for settlement in settlements:
        for item in settlement['items']:
            if (key := counted_item_key(item)) is not None:
                counts[key] += 1
    return ItemPriors(MappingProxyType(counts))


@lru_cache(maxsize=1)
def load_item_priors() -> ItemPriors:
    path = Path(__file__).with_name('item_priors.json')
    try:
        rows = json.loads(path.read_text(encoding='utf-8'))['counts']
        counts = {(g, c, w, h, p): n for g, c, w, h, p, n in rows if n > 0}
    except (OSError, KeyError, ValueError, TypeError):
        counts = {}
    return ItemPriors(MappingProxyType(counts))
