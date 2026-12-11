from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .catalog_geometry import verify_catalog_geometry
from .revealed_matcher import _atlas_matches
from .record_version import version_fields
from .screen import MONEY, Text, amount, clean, inside, player_badge

if TYPE_CHECKING:
    from .facts import Fact
    from .valuation import Collectible


GRID_X0 = 887.5
GRID_Y0 = 290.0
GRID_DX = 51.5
GRID_DY = 51.5
GRID_COLS = 12
GRID_ROWS = 10

OUTCOME_TITLES = {
    '满载而归': 'won',
    '失之交臂': 'lost',
    '焉知非福': 'compensated',
}
SLOT_CENTERS = (490, 625, 760)
SELF_BADGE_POS = (447, 667)


@dataclass(frozen=True)
class SettlementItem:
    row: int
    col: int
    width: int
    height: int
    grade: str
    category: str | None = None
    price: int | None = None
    confidence: float = 0.0
    ambiguous: bool = True


@dataclass(frozen=True)
class SettlementSummary:
    outcome: str | None
    blind_box_value: int | None
    winner_spend: int | None
    winner_profit: int | None
    own_pnl: int | None
    rival_pnls: tuple[int, ...]
    items: tuple[SettlementItem, ...]
    total_cells: int
    grade_counts: tuple[tuple[str, int], ...]
    ready: bool
    reconciled: bool = True
    residual: int = 0


def _signed_amount(raw: str) -> int | None:
    text = clean(raw)
    if not text:
        return None
    sign = -1 if text[0] in ('-', '－', '—') else 1
    body = text.lstrip('+-－—')
    if not re.fullmatch(MONEY, body):
        return None
    val = amount(body)
    return sign * val if val is not None else None


def _box_signed(words: list[Text], x1: int, y1: int, x2: int, y2: int) -> int | None:
    vals = []
    for word in inside(words, x1, y1, x2, y2):
        val = _signed_amount(word.value)
        if val is not None:
            vals.append(val)
    return vals[0] if len(set(vals)) == 1 else None


def _box_unsigned(words: list[Text], x1: int, y1: int, x2: int, y2: int) -> int | None:
    vals = []
    for word in inside(words, x1, y1, x2, y2):
        val = amount(word.value)
        if val is not None:
            vals.append(val)
    return vals[0] if len(set(vals)) == 1 else None


def _classify_settlement_grade(rim: np.ndarray, full: np.ndarray) -> str:
    col = rim[(rim[:, 2] > 50) & (rim[:, 1] > 35)]
    if len(col) < 6:
        col = full[(full[:, 2] > 55) & (full[:, 1] > 45)]
    if len(col) == 0:
        return '?'
    red_frac = float(((col[:, 0] <= 10) | (col[:, 0] >= 170)).mean())
    if red_frac > 0.5:
        return 'Z'
    hue = float(np.median(col[:, 0]))
    if 11 <= hue <= 38:
        return 'S'
    if 40 <= hue <= 95:
        return 'C'
    if 96 <= hue <= 124:
        return 'B'
    if 125 <= hue <= 168:
        return 'A'
    return '?'


def _disputed_exact_price(
    price: int, support: int, scores: dict[tuple[str, int], tuple[int, int]],
) -> bool:
    # A weak exact-orientation winner can meet the lead threshold only because
    # a close, different-price rotated candidate was left out of the comparison.
    return (price >= 500_000 and 8 <= support <= 9
            and any(other_price != price and other_support >= .8 * support and other_total > 0
                    and other_support / other_total >= .60
                    for (_, other_price), (other_support, other_total) in scores.items()))


def segment_settlement_items(
    image: np.ndarray, *, match_items: bool = True, embedder=None, diagnostics: list[dict] | None = None,
) -> tuple[int, tuple[SettlementItem, ...]]:
    """从 1920×1080 结算界面右侧的 12×10 网格切分每件已揭晓藏品并可选做 SIFT 匹配。"""
    if not isinstance(image, np.ndarray) or image.shape != (1080, 1920, 3) or image.dtype != np.uint8:
        return 0, ()
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    occ = [[False] * GRID_COLS for _ in range(GRID_ROWS)]
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x1, y1 = round(GRID_X0 + c * GRID_DX) + 3, round(GRID_Y0 + r * GRID_DY) + 3
            x2, y2 = round(GRID_X0 + (c + 1) * GRID_DX) - 6, round(GRID_Y0 + (r + 1) * GRID_DY) - 6
            patch_v = hsv[y1:y2, x1:x2, 2]
            patch_s = hsv[y1:y2, x1:x2, 1]
            if np.percentile(patch_v, 95) > 38 or np.percentile(patch_s, 90) > 45:
                occ[r][c] = True

    def has_v_seam(r: int, c: int) -> bool:
        sx = round(GRID_X0 + (c + 1) * GRID_DX) - 2
        top = round(GRID_Y0 + r * GRID_DY)
        y1, y2 = round(GRID_Y0 + r * GRID_DY) + 5, round(GRID_Y0 + (r + 1) * GRID_DY) - 8
        # A dark icon can span the middle of a single tile and look like a
        # seam. A real vertical divider also reaches the top tile border.
        top_edge = gray[top + 2:top + 7, sx - 2:sx + 3].min(axis=1) < 45
        return (float(top_edge.mean()) >= 0.80
                and float((gray[y1:y2, sx - 2:sx + 3].min(axis=1) < 45).mean()) > 0.80)

    def has_h_seam(r: int, c: int) -> bool:
        sy = round(GRID_Y0 + (r + 1) * GRID_DY) - 2
        left = round(GRID_X0 + c * GRID_DX)
        x1, x2 = round(GRID_X0 + c * GRID_DX) + 5, round(GRID_X0 + (c + 1) * GRID_DX) - 8
        left_edge = gray[sy - 2:sy + 3, left + 2:left + 7].min(axis=0) < 45
        return (float(left_edge.mean()) >= 0.80
                and float((gray[sy - 2:sy + 3, x1:x2].min(axis=0) < 45).mean()) > 0.80)

    def item_outer_patches(r0: int, c0: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """合并整件包围盒后只采样外圈 3px 边框与四角，避免多格藏品内部子格边框切到物体颜色。"""
        x1, y1 = round(GRID_X0 + c0 * GRID_DX) + 2, round(GRID_Y0 + r0 * GRID_DY) + 2
        x2, y2 = round(GRID_X0 + (c0 + w) * GRID_DX) - 5, round(GRID_Y0 + (r0 + h) * GRID_DY) - 5
        p = hsv[y1:y2, x1:x2]
        rim = np.concatenate([
            p[:3, :, :].reshape(-1, 3), p[-3:, :, :].reshape(-1, 3),
            p[:, :3, :].reshape(-1, 3), p[:, -3:, :].reshape(-1, 3),
            p[:8, :8, :].reshape(-1, 3), p[:8, -8:, :].reshape(-1, 3),
            p[-8:, :8, :].reshape(-1, 3), p[-8:, -8:, :].reshape(-1, 3),
        ])
        return rim, p.reshape(-1, 3)

    visited = [[False] * GRID_COLS for _ in range(GRID_ROWS)]
    items: list[SettlementItem] = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if not occ[r][c] or visited[r][c]:
                continue
            stack = [(r, c)]
            comp: list[tuple[int, int]] = []
            visited[r][c] = True
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                if cc + 1 < GRID_COLS and occ[cr][cc + 1] and not visited[cr][cc + 1] and not has_v_seam(cr, cc):
                    visited[cr][cc + 1] = True
                    stack.append((cr, cc + 1))
                if cc - 1 >= 0 and occ[cr][cc - 1] and not visited[cr][cc - 1] and not has_v_seam(cr, cc - 1):
                    visited[cr][cc - 1] = True
                    stack.append((cr, cc - 1))
                if cr + 1 < GRID_ROWS and occ[cr + 1][cc] and not visited[cr + 1][cc] and not has_h_seam(cr, cc):
                    visited[cr + 1][cc] = True
                    stack.append((cr + 1, cc))
                if cr - 1 >= 0 and occ[cr - 1][cc] and not visited[cr - 1][cc] and not has_h_seam(cr - 1, cc):
                    visited[cr - 1][cc] = True
                    stack.append((cr - 1, cc))
            rs = [cell[0] for cell in comp]
            cs = [cell[1] for cell in comp]
            r0, c0 = min(rs), min(cs)
            w, h = max(cs) - c0 + 1, max(rs) - r0 + 1
            if len(comp) != w * h:
                continue
            rim, full = item_outer_patches(r0, c0, w, h)
            grade = _classify_settlement_grade(rim, full)
            category: str | None = None
            price: int | None = None
            confidence = 0.0
            ambiguous = True
            price_conflict = False
            audit = {'row': r0, 'col': c0, 'width': w, 'height': h, 'grade': grade,
                     'sift_candidates': [], 'r1': None,
                     'r1_attempted': False, 'r1_used': False,
                     'catalog_geometry_attempted': False, 'catalog_geometry': None} if diagnostics is not None else None
            if match_items and grade in ('Z', 'S', 'A', 'B', 'C'):
                x1, y1 = round(GRID_X0 + c0 * GRID_DX), round(GRID_Y0 + r0 * GRID_DY)
                x2, y2 = round(GRID_X0 + (c0 + w) * GRID_DX) - 4, round(GRID_Y0 + (r0 + h) * GRID_DY) - 4
                crop = cv2.resize(
                    image[y1:y2, x1:x2],
                    (round(w * 67.7) - 5, round(h * 67.8) - 5),
                    interpolation=cv2.INTER_CUBIC,
                )
                scores: dict[tuple[str, int], tuple[int, int]] = {}
                exact_scores: dict[tuple[str, int], tuple[int, int]] = {}
                for cand_w, cand_h in ((w, h),) if w == h else ((w, h), (h, w)):
                    for cat, p_val, sup, tot in _atlas_matches(crop, grade, cand_w, cand_h, min_features=6, min_matches=3):
                        if audit is not None:
                            audit['sift_candidates'].append({'category': cat, 'price': p_val, 'support': sup,
                                                             'total': tot, 'width': cand_w, 'height': cand_h})
                        key = (cat, p_val)
                        cand = (sup, tot)
                        if cand > scores.get(key, (0, 0)):
                            scores[key] = cand
                        if (cand_w, cand_h) == (w, h) and cand > exact_scores.get(key, (0, 0)):
                            exact_scores[key] = cand
                if scores:
                    exact_ordered = sorted(exact_scores.items(), key=lambda pair: pair[1], reverse=True)
                    if exact_ordered:
                        _, (exact_support, exact_total) = exact_ordered[0]
                        exact_rival = exact_ordered[1][1][0] if len(exact_ordered) > 1 else 0
                        exact_trusted = (exact_support >= 8 and exact_total > 0
                                         and exact_support / exact_total >= 0.60
                                         and exact_support >= 1.8 * exact_rival and exact_support - exact_rival >= 4)
                    else:
                        exact_trusted = False
                    ordered = exact_ordered if exact_trusted else sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
                    (category, price), (support, total) = ordered[0]
                    rival = ordered[1][1][0] if len(ordered) > 1 else 0
                    confidence = support / total if total else 0.0
                    ambiguous = not (support >= 8 and confidence >= 0.60 and support >= 1.8 * rival and support - rival >= 4)
                    price_conflict = exact_trusted and _disputed_exact_price(price, support, scores)
                    ambiguous |= price_conflict
                emb = None
                if embedder is not None and (price is None or ambiguous):
                    if audit is not None:
                        audit['r1_attempted'] = True
                    raw_crop = image[y1:y2, x1:x2]
                    emb = embedder.match_crop(raw_crop, grade, w, h, min_similarity=0.80, min_margin=0.08)
                    if emb is None:
                        emb = embedder.match_crop(raw_crop, grade, w, h, min_similarity=0.74, min_margin=0.20)
                    if (emb is not None and (price is None or emb.margin >= 0.12 or emb.similarity >= 0.85)
                            and (not price_conflict or (emb.category, emb.price) == (category, price))):
                        category = emb.category
                        price = emb.price
                        confidence = max(confidence, emb.similarity)
                        ambiguous = emb.margin < 0.14
                        if audit is not None:
                            audit['r1_used'] = True
                if ambiguous and (price_conflict or any(p >= 500_000 for _, p in scores)):
                    verified = verify_catalog_geometry(image[y1:y2, x1:x2], grade, w, h)
                    if audit is not None:
                        audit['catalog_geometry_attempted'] = True
                        audit['catalog_geometry'] = asdict(verified) if verified is not None else None
                    if (verified is not None
                            and (emb is None or emb.margin < .14
                                 or (emb.category, emb.price) == (verified.category, verified.price))):
                        category, price = verified.category, verified.price
                        confidence = verified.support / verified.matches
                        ambiguous = False
                if audit is not None and embedder is not None:
                    # Capture even a below-threshold result without changing the actual decision.
                    raw_emb = embedder.match_crop(image[y1:y2, x1:x2], grade, w, h,
                                                  min_similarity=-1.0, min_margin=-1.0)
                    audit['r1'] = asdict(raw_emb) if raw_emb is not None else None
            if audit is not None:
                audit['sift_price_conflict'] = price_conflict
                audit['pre_reconciliation'] = {'grade': grade, 'category': category, 'price': price,
                                               'confidence': round(confidence, 4), 'ambiguous': ambiguous}
                diagnostics.append(audit)
            items.append(SettlementItem(r0, c0, w, h, grade, category, price, round(confidence, 4), ambiguous))
    total_cells = sum(sum(row) for row in occ)
    return total_cells, tuple(sorted(items, key=lambda item: (item.row, item.col)))


def parse_settlement_summary(
    raw_words: list[Text], image: np.ndarray | None, *, match_items: bool = True, embedder=None,
    diagnostics: list[dict] | None = None,
) -> SettlementSummary:
    words = [Text(clean(word.value), word.x, word.y) for word in raw_words]
    title_words = inside(words, 750, 135, 1180, 272)
    outcome = next((val for word in title_words for key, val in OUTCOME_TITLES.items() if key in word.value), None)
    blind_box_value = _box_unsigned(words, 430, 475, 602, 525)
    winner_spend = _box_unsigned(words, 648, 475, 822, 525)
    winner_profit = _box_signed(words, 510, 570, 735, 625)

    own_pnl: int | None = winner_profit if outcome == 'won' else None
    rival_pnls: list[int] = []
    slot_pnls: list[int] = []
    for slot_x in SLOT_CENTERS:
        label_words = inside(words, slot_x - 45, 720, slot_x + 45, 760)
        pnl = _box_signed(words, slot_x - 62, 758, slot_x + 62, 805)
        if pnl is not None:
            slot_pnls.append(pnl)
        is_1p = any(word.value == '1p' for word in label_words)
        if not is_1p and image is not None and slot_x == SLOT_CENTERS[0] and outcome in ('lost', 'compensated'):
            is_1p = player_badge(image, *SELF_BADGE_POS) == 'red'
        if outcome != 'won' and is_1p and own_pnl is None:
            own_pnl = pnl
        elif pnl is not None:
            rival_pnls.append(pnl)

    total_cells, items = (
        segment_settlement_items(image, match_items=match_items, embedder=embedder, diagnostics=diagnostics)
        if image is not None else (0, ())
    )
    grade_counts = tuple(sorted(Counter(item.grade for item in items if item.grade in ('Z', 'S', 'A', 'B', 'C')).items()))
    ready = (
        outcome is not None
        and blind_box_value is not None
        and winner_spend is not None
        and (len(slot_pnls) >= 2 or outcome == 'won')
    )
    return SettlementSummary(
        outcome=outcome,
        blind_box_value=blind_box_value,
        winner_spend=winner_spend,
        winner_profit=winner_profit,
        own_pnl=own_pnl,
        rival_pnls=tuple(rival_pnls),
        items=items,
        total_cells=total_cells,
        grade_counts=grade_counts,
        ready=ready,
    )


def _passes_known_facts(
    items: tuple[SettlementItem, ...], total_cells: int, known_facts: tuple['Fact', ...],
    *, rel_tol: float = 0.0,
) -> bool:
    if not known_facts:
        return True
    item_area = sum(item.width * item.height for item in items)
    full_board = abs(item_area - total_cells) <= 1 and all(item.price is not None for item in items)
    for fact in known_facts:
        if fact.scope not in ('grade', 'category', 'all') or fact.metric not in ('total', 'per_item', 'per_cell', 'count'):
            continue
        if fact.scope == 'all':
            matched = items
        elif fact.scope == 'grade':
            matched = tuple(item for item in items if item.grade == fact.group)
        else:
            matched = tuple(item for item in items if item.category == fact.group)
        if not full_board:
            continue
        if fact.metric == 'count' and len(matched) != fact.value:
            return False
        if fact.metric == 'total':
            total = sum(item.price or 0 for item in matched)
            tol = max(50, len(matched), round(fact.value * rel_tol))
            if abs(total - fact.value) > tol:
                return False
        elif fact.metric == 'per_item' and matched:
            total = sum(item.price or 0 for item in matched)
            expected = fact.value * len(matched)
            tol = max(100, len(matched) * 2, round(expected * rel_tol))
            if abs(total - expected) > tol:
                return False
        elif fact.metric == 'per_cell' and matched:
            cells = sum(item.width * item.height for item in matched)
            total = sum(item.price or 0 for item in matched)
            expected = fact.value * cells
            tol = max(100, cells * 2, round(expected * rel_tol))
            if abs(total - expected) > tol:
                return False
    return True


def reconcile_settlement(
    summary: SettlementSummary,
    catalog: tuple['Collectible', ...],
    known_facts: tuple['Fact', ...] = (),
    *,
    max_changes: int = 3,
    confidence_cutoff: float = 0.75,
) -> SettlementSummary:
    """对齐整盒总价，保留仅由对账推定的单件标签的歧义。"""
    if not summary.ready or summary.blind_box_value is None or not summary.items:
        return replace(summary, reconciled=False, residual=summary.blind_box_value or 0)
    current_sum = sum(item.price or 0 for item in summary.items)
    gap = summary.blind_box_value - current_sum
    missing = sum(item.price is None for item in summary.items)
    if missing > max_changes:
        return replace(summary, reconciled=False, residual=gap)
    if missing == 0 and gap == 0 and _passes_known_facts(summary.items, summary.total_cells, known_facts):
        grades = tuple(sorted(Counter(i.grade for i in summary.items if i.grade in ('Z', 'S', 'A', 'B', 'C')).items()))
        return replace(summary, grade_counts=grades, reconciled=True, residual=0)

    def _collect_candidates(allow_cross_grade: bool, rel_tol: float) -> list[tuple[int, list[tuple[str, str, int, int]]]]:
        grade_clues = {
            fact.group: (fact.metric, fact.value)
            for fact in known_facts
            if fact.scope == 'grade' and fact.metric in ('cells', 'count', 'per_item', 'per_cell', 'total')
        }
        cur_cells: dict[str, int] = defaultdict(int)
        for it in summary.items:
            cur_cells[it.grade] += it.width * it.height
        deficit_grades = {
            g for g, (metric, val) in grade_clues.items()
            if (metric == 'cells' and cur_cells.get(g, 0) < val) or metric in ('per_item', 'per_cell', 'total', 'count')
        }
        found: list[tuple[int, list[tuple[str, str, int, int]]]] = []
        for idx, item in enumerate(summary.items):
            large_multi = allow_cross_grade and item.width * item.height >= 4 and bool(deficit_grades)
            if not item.ambiguous and item.confidence >= confidence_cutoff and not large_multi:
                continue
            dims = {(item.width, item.height), (item.height, item.width)}
            seen_triples: set[tuple[str, str, int]] = set()
            same_cat: list[tuple[str, str, int, int]] = []
            cross_cat: list[tuple[str, str, int, int]] = []
            cross_grade: list[tuple[str, str, int, int]] = []
            for row in sorted(catalog, key=lambda r: (r.width, r.height) != (item.width, item.height)):
                if (row.width, row.height) not in dims:
                    continue
                if not allow_cross_grade and row.grade != item.grade:
                    continue
                if row.grade != item.grade and deficit_grades and row.grade not in deficit_grades:
                    continue
                triple = (row.grade, row.category, row.price)
                if triple in seen_triples or (row.grade == item.grade and row.category == item.category and row.price == item.price):
                    continue
                seen_triples.add(triple)
                rot_pen = 0 if (row.width, row.height) == (item.width, item.height) else 1
                if row.grade != item.grade:
                    base_pen = 2 if (item.ambiguous or item.confidence < confidence_cutoff) else 3
                    cross_grade.append((row.grade, row.category, row.price, base_pen * 10 + rot_pen))
                elif row.category == item.category:
                    same_cat.append((row.grade, row.category, row.price, rot_pen))
                else:
                    cross_cat.append((row.grade, row.category, row.price, 10 + rot_pen))
            opts = sorted(same_cat + cross_cat + cross_grade, key=lambda opt: opt[3])
            if opts:
                found.append((idx, opts))
        return found

    base_items = list(summary.items)

    def _search_reconcile(allow_cross_grade: bool, rel_tol: float) -> SettlementSummary | None:
        candidates_per_item = _collect_candidates(allow_cross_grade, rel_tol)

        def finalize_solution(changes: list[tuple[int, str, str, int, int]]) -> SettlementSummary | None:
            updated = list(base_items)
            for idx, gr, cat, price, _ in changes:
                old = updated[idx]
                # The selected assignment fits the totals. It supplies no new visual evidence for the cell.
                updated[idx] = replace(old, grade=gr, category=cat, price=price, ambiguous=True)
            res_items = tuple(updated)
            if any(item.price is None for item in res_items) or not _passes_known_facts(
                res_items, summary.total_cells, known_facts, rel_tol=rel_tol,
            ):
                return None
            grades = tuple(sorted(Counter(i.grade for i in res_items if i.grade in ('Z', 'S', 'A', 'B', 'C')).items()))
            return replace(summary, items=res_items, grade_counts=grades, reconciled=True, residual=0)

        def try_changes(changes: list[tuple[int, str, str, int, int]]) -> tuple[int, SettlementSummary] | None:
            solved = finalize_solution(changes)
            if solved is None:
                return None
            penalty = sum(c[4] for c in changes)
            return penalty, solved

        for target_k in range(max(1, missing), max_changes + 1):
            solutions: list[tuple[int, SettlementSummary]] = []
            if target_k == 1:
                for idx, opts in candidates_per_item:
                    cur_p = base_items[idx].price or 0
                    for gr, cat, price, pen in opts:
                        if price - cur_p == gap:
                            if cand := try_changes([(idx, gr, cat, price, pen)]):
                                solutions.append(cand)
            elif target_k == 2:
                for a in range(len(candidates_per_item)):
                    ia, opts_a = candidates_per_item[a]
                    pa0 = base_items[ia].price or 0
                    for gr_a, cat_a, pa, pen_a in opts_a:
                        da = pa - pa0
                        for b in range(a + 1, len(candidates_per_item)):
                            ib, opts_b = candidates_per_item[b]
                            pb0 = base_items[ib].price or 0
                            for gr_b, cat_b, pb, pen_b in opts_b:
                                if da + (pb - pb0) == gap:
                                    if cand := try_changes([(ia, gr_a, cat_a, pa, pen_a), (ib, gr_b, cat_b, pb, pen_b)]):
                                        solutions.append(cand)
            elif target_k == 3 and not allow_cross_grade:
                pair_map: dict[int, list[tuple[int, tuple[int, str, str, int, int], tuple[int, str, str, int, int]]]] = defaultdict(list)
                for a in range(len(candidates_per_item)):
                    ia, opts_a = candidates_per_item[a]
                    pa0 = base_items[ia].price or 0
                    for gr_a, cat_a, pa, pen_a in opts_a:
                        da = pa - pa0
                        for b in range(a + 1, len(candidates_per_item)):
                            ib, opts_b = candidates_per_item[b]
                            pb0 = base_items[ib].price or 0
                            for gr_b, cat_b, pb, pen_b in opts_b:
                                pair_map[da + (pb - pb0)].append((ib, (ia, gr_a, cat_a, pa, pen_a), (ib, gr_b, cat_b, pb, pen_b)))
                for c in range(2, len(candidates_per_item)):
                    ic, opts_c = candidates_per_item[c]
                    pc0 = base_items[ic].price or 0
                    for gr_c, cat_c, pc, pen_c in opts_c:
                        need = gap - (pc - pc0)
                        for ib, ch_a, ch_b in pair_map.get(need, ()):
                            if ib < ic:
                                if cand := try_changes([ch_a, ch_b, (ic, gr_c, cat_c, pc, pen_c)]):
                                    solutions.append(cand)
                                if len(solutions) >= 24:
                                    break
                    if len(solutions) >= 24:
                        break
            if solutions:
                solutions.sort(key=lambda pair: pair[0])
                best_pen = solutions[0][0]
                tied = [sol for pen, sol in solutions if pen == best_pen]
                if len(tied) > 1:
                    winner_items = list(tied[0].items)
                    for item_idx in range(len(winner_items)):
                        variants = {
                            (sol.items[item_idx].grade, sol.items[item_idx].category, sol.items[item_idx].price)
                            for sol in tied
                        }
                        if len(variants) > 1:
                            winner_items[item_idx] = replace(winner_items[item_idx], ambiguous=True)
                    return replace(tied[0], items=tuple(winner_items))
                return tied[0]
        return None

    for allow_cross, tol in ((False, 0.0), (False, 0.02), (True, 0.0), (True, 0.02)):
        if solved := _search_reconcile(allow_cross, tol):
            return solved

    if missing == 0 and gap == 0 and _passes_known_facts(summary.items, summary.total_cells, known_facts, rel_tol=0.02):
        grades = tuple(sorted(Counter(i.grade for i in summary.items if i.grade in ('Z', 'S', 'A', 'B', 'C')).items()))
        return replace(summary, grade_counts=grades, reconciled=True, residual=0)

    return replace(summary, reconciled=False, residual=gap)


def _write_reconciled_crops(data_dir: Path, stamp: str, image: np.ndarray, items: tuple[SettlementItem, ...]) -> None:
    crops_root = data_dir / 'crops'
    for item in items:
        if item.grade not in ('Z', 'S', 'A', 'B', 'C'):
            continue
        if item.ambiguous:
            continue
        x1, y1 = round(GRID_X0 + item.col * GRID_DX), round(GRID_Y0 + item.row * GRID_DY)
        x2 = round(GRID_X0 + (item.col + item.width) * GRID_DX) - 4
        y2 = round(GRID_Y0 + (item.row + item.height) * GRID_DY) - 4
        tag = f'{item.grade}_{item.category or "unknown"}_{item.width}x{item.height}_{item.price or 0}'
        crop_dir = crops_root / tag
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_ok, crop_buf = cv2.imencode('.png', cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_RGB2BGR))
        if crop_ok:
            (crop_dir / f'{stamp}_r{item.row}c{item.col}.png').write_bytes(crop_buf.tobytes())


def save_settlement_sample(
    data_dir: Path, stamp: str, image: np.ndarray, summary: SettlementSummary, extra_meta: dict | None = None,
) -> Path:
    """将完整结算画面与对账结果写入数据集，未对账一致时不写裁图以防误标记污染。"""
    settlement_dir = data_dir / 'settlements'
    settlement_dir.mkdir(parents=True, exist_ok=True)
    image_path = settlement_dir / f'{stamp}.png'
    ok, encoded = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if ok:
        image_path.write_bytes(encoded.tobytes())

    if summary.reconciled:
        _write_reconciled_crops(data_dir, stamp, image, summary.items)

    record = {
        'stamp': stamp,
        **version_fields(),
        'image': str(image_path),
        'outcome': summary.outcome,
        'blind_box_value': summary.blind_box_value,
        'winner_spend': summary.winner_spend,
        'winner_profit': summary.winner_profit,
        'own_pnl': summary.own_pnl,
        'rival_pnls': list(summary.rival_pnls),
        'total_cells': summary.total_cells,
        'grade_counts': dict(summary.grade_counts),
        'z_count': dict(summary.grade_counts).get('Z', 0),
        'reconciled': summary.reconciled,
        'residual': summary.residual,
        'items': [asdict(item) for item in summary.items],
    }
    if extra_meta:
        record.update(extra_meta)
    dataset_path = settlement_dir / 'dataset.jsonl'
    with dataset_path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return dataset_path


def reconcile_dataset_file(
    data_dir: Path, catalog: tuple['Collectible', ...], *, resegment_from_image: bool = False, embedder=None,
) -> dict[str, int]:
    """重新对账并清洗已有 dataset.jsonl 与误标记 crops 目录。"""
    from .board import BoardItem
    from .facts import Fact, validate_fact

    dataset_path = data_dir / 'settlements' / 'dataset.jsonl'
    if not dataset_path.is_file():
        return {'total': 0, 'reconciled': 0, 'unreconciled': 0}

    rows = [json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    updated_rows: list[dict] = []
    valid_crops: dict[str, set[str]] = {}
    reconciled_cnt = 0
    for row in rows:
        stamp = str(row.get('stamp') or '')
        known_facts: tuple[Fact, ...] = ()
        match_file = row.get('match_file')
        if match_file and Path(match_file).is_file():
            match_data = json.loads(Path(match_file).read_text(encoding='utf-8'))
            raw_facts = []
            for snap in match_data.get('final_snapshots') or []:
                raw_facts = snap.get('facts') or raw_facts
            candidate_facts = tuple(Fact(f['scope'], f['group'], f['metric'], int(f['value'])) for f in raw_facts)
            item_board = tuple(
                BoardItem(
                    r['row'], r['col'], r['width'], r['height'], r['width'] * r['height'],
                    r['grade'], r.get('category'), (), True, True, r.get('price'),
                )
                for r in row.get('items', [])
            )
            known_facts = tuple(f for f in candidate_facts if validate_fact(f, catalog, item_board) is None)

        img_path = Path(row['image']) if row.get('image') else None
        png_img: np.ndarray | None = None
        if (resegment_from_image or int(row.get('residual') or 0) != 0) and img_path is not None and img_path.is_file():
            buf = np.frombuffer(img_path.read_bytes(), np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is not None:
                png_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                total_cells_new, items = segment_settlement_items(png_img, match_items=True, embedder=embedder)
                if total_cells_new:
                    row['total_cells'] = total_cells_new

        if png_img is None:
            items = tuple(
                SettlementItem(
                    r['row'], r['col'], r['width'], r['height'], r['grade'],
                    r.get('category'), r.get('price'), float(r.get('confidence', 0.0)), bool(r.get('ambiguous', True)),
                )
                for r in row.get('items', [])
            )
        summary = SettlementSummary(
            outcome=row.get('outcome'),
            blind_box_value=row.get('blind_box_value'),
            winner_spend=row.get('winner_spend'),
            winner_profit=row.get('winner_profit'),
            own_pnl=row.get('own_pnl'),
            rival_pnls=tuple(row.get('rival_pnls') or ()),
            items=items,
            total_cells=int(row.get('total_cells') or 0),
            grade_counts=tuple((k, int(v)) for k, v in (row.get('grade_counts') or {}).items()),
            ready=bool(row.get('blind_box_value') is not None and items),
        )
        rec = reconcile_settlement(summary, catalog, known_facts)
        row['reconciled'] = rec.reconciled
        row['residual'] = rec.residual
        if rec.reconciled:
            reconciled_cnt += 1
            row['items'] = [asdict(item) for item in rec.items]
            row['grade_counts'] = dict(rec.grade_counts)
            if png_img is not None and stamp:
                _write_reconciled_crops(data_dir, stamp, png_img, rec.items)
            if stamp:
                tags = valid_crops.setdefault(stamp, set())
                for item in rec.items:
                    if item.grade in ('Z', 'S', 'A', 'B', 'C') and not item.ambiguous:
                        tags.add(f'{item.grade}_{item.category or "unknown"}_{item.width}x{item.height}_{item.price or 0}/'
                                 f'{stamp}_r{item.row}c{item.col}.png')
        updated_rows.append(row)

    crops_root = data_dir / 'crops'
    if crops_root.is_dir():
        for tag_dir in crops_root.iterdir():
            if not tag_dir.is_dir() or tag_dir.name.startswith('board_'):
                continue
            for crop_file in tag_dir.glob('*.png'):
                stamp = '_'.join(crop_file.stem.split('_')[:2])
                if stamp in {str(r.get('stamp') or '') for r in updated_rows}:
                    expected_rel = f'{tag_dir.name}/{crop_file.name}'
                    if expected_rel not in valid_crops.get(stamp, set()):
                        crop_file.unlink()
            if not any(tag_dir.iterdir()):
                tag_dir.rmdir()

    dataset_path.write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in updated_rows),
        encoding='utf-8',
    )
    return {'total': len(updated_rows), 'reconciled': reconciled_cnt, 'unreconciled': len(updated_rows) - reconciled_cnt}
