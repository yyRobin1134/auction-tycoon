"""Displayed average precision and integer subtotal bounds."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, gcd
import re

from .screen import MONEY, amount, clean


_GROUPED = re.compile(r'^[1-9][0-9]{0,2}(?:[,.][0-9]{3})+$')


@dataclass(frozen=True)
class AveragePrecision:
    center: Fraction
    quantum: Fraction
    decimal_places: int
    unit: str
    separators: str
    ambiguous_separator: bool = False

    def as_record(self) -> dict:
        return {
            'center': str(self.center), 'display_quantum': str(self.quantum),
            'decimal_places': self.decimal_places, 'unit': self.unit, 'separators': self.separators,
            'rounding': 'nearest_assumed_inclusive',
            'ambiguous_separator': self.ambiguous_separator,
        }


def average_precision(token: str) -> AveragePrecision | None:
    """Use the same accepted numeral grammar as the OCR parser, retaining its scale."""
    text = clean(token)
    if not re.fullmatch(MONEY, text) or amount(text, allow_decimal=True) is None:
        return None
    unit = '万' if text.endswith('万') else ''
    scale = 10_000 if unit else 1
    body = text.removesuffix('万')
    if _GROUPED.fullmatch(body):
        digits = body.replace(',', '').replace('.', '')
        ambiguous = body.count('.') == 1 and ',' not in body
        return AveragePrecision(Fraction(int(digits) * scale), Fraction(scale), 0, unit,
                                ''.join(ch for ch in body if ch in ',.'), ambiguous)
    whole, dot, fraction = body.rpartition('.')
    decimal_places = len(fraction) if dot else 0
    quantum = Fraction(scale, 10 ** decimal_places)
    center = int((whole + fraction).replace(',', '').replace('.', '')) * quantum
    return AveragePrecision(center, quantum, decimal_places, unit,
                            ''.join(ch for ch in body if ch in ',.'))


def subtotal_band(precision: AveragePrecision, quantity: int, *, price_step: int = 1,
                  known_subtotal: int | None = None, fixed_floor: int = 0) -> tuple[int, int] | None:
    """Intersect rounded-average bounds with the integer price grid and known amounts."""
    if precision.ambiguous_separator or quantity < 1 or price_step < 1:
        return None
    radius = precision.quantum / 2
    lower = max(fixed_floor, ceil((precision.center - radius) * quantity))
    upper = floor((precision.center + radius) * quantity)
    lower = ((lower + price_step - 1) // price_step) * price_step
    upper = (upper // price_step) * price_step
    if known_subtotal is not None:
        if lower <= known_subtotal <= upper and known_subtotal % price_step == 0:
            return known_subtotal, known_subtotal
        return None
    return (lower, upper) if lower <= upper else None


def subtotal_options(precision: AveragePrecision, quantities: tuple[int, ...], catalog_prices: tuple[int, ...],
                     *, known_subtotal: int | None = None, fixed_floor: int = 0) -> dict[int, tuple[int, int]]:
    """Retain all candidate quantities on the catalog lattice, a necessary feasibility check."""
    step = gcd(*catalog_prices)
    if not step:
        return {}
    return {count: interval for count in quantities
            if (interval := subtotal_band(precision, count, price_step=step, known_subtotal=known_subtotal,
                                          fixed_floor=fixed_floor)) is not None}
