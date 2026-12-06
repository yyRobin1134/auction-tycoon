"""Read the exposed auction-board clues from a 1920x1080 RGB client frame.

Coordinates are zero-based. Dark cells are unobserved, not necessarily empty.
A dashed tile reveals a location, but does not establish the item's extent.
"""
from dataclasses import dataclass, replace
import base64
import zlib

import cv2
import numpy as np

from .revealed_matcher import has_z_artwork


@dataclass(frozen=True)
class BoardItem:
    row: int
    col: int
    width: int | None
    height: int | None
    cells: int | None
    grade: str | None
    category: str | None
    visible_cells: tuple[tuple[int, int], ...]
    outline_confirmed: bool
    revealed: bool = False
    exact_price: int | None = None
    highest_quality: bool = False
    highest_value: bool = False


def new_solid_outline(before: tuple[BoardItem, ...], after: tuple[BoardItem, ...]) -> BoardItem | None:
    """从保持稳定的盘面中找出唯一新增的完整轮廓，允许虚线位置扩展。"""
    old = {item.visible_cells: item for item in before if item.outline_confirmed}
    current = {item.visible_cells: item for item in after if item.outline_confirmed}
    if not old.keys() <= current.keys():
        return None
    if any((item.grade, item.category, item.revealed) != (current[cells].grade, current[cells].category,
                                                        current[cells].revealed)
           for cells, item in old.items()):
        return None
    added = current.keys() - old.keys()
    if len(added) != 1:
        return None
    item = current[next(iter(added))]
    occupied = {cell for footprint in old for cell in footprint}
    if occupied.intersection(item.visible_cells):
        return None
    return item


def revealed_target_item(before: tuple[BoardItem, ...], after: tuple[BoardItem, ...]) -> BoardItem | None:
    """找出唯一新增轮廓，或在原轮廓基础上唯一补充了属性的藏品。"""
    added = new_solid_outline(before, after)
    if added is not None:
        return added
    old = {item.visible_cells: item for item in before if item.outline_confirmed}
    current = {item.visible_cells: item for item in after if item.outline_confirmed}
    if old.keys() != current.keys():
        return None
    changed: list[BoardItem] = []
    for cells, prev in old.items():
        cur = current[cells]
        if prev == cur:
            continue
        if ((prev.grade is not None and cur.grade != prev.grade)
                or (prev.category is not None and cur.category != prev.category)
                or (prev.revealed and not cur.revealed)):
            return None
        if (prev.grade, prev.category, prev.revealed) != (cur.grade, cur.category, cur.revealed):
            changed.append(cur)
    return changed[0] if len(changed) == 1 else None


# 按游戏图鉴的品类标签核对过的六种盘面图标。
_SYMBOLS = (
    ('日用服饰', 'eJyVkDEKwkAURCekSJnWbk8iexWPYSFEK6/lDbzCgoWdBiwMZM3L349pxCbDMFs8dmZZaYUiJM9JCsBRba/GnFVRLOPmOIhBLepQQ4qkmhzIFZzhDi+KcudH8Dx5XqycZ2quMPa62dLeSsvSd7zFmlX7E/6Dh4PRwfR74/0pYMthtwDTZs0fLJoBcKN8Lw=='),
    ('战术装备', 'eJx1kDEOwjAMRX/o4I1cAKmcpLkWW8rJaMVFcoSMHqp8bCMkllrRj/0U2/oBTiNtcfXQJXQOlNV1YjxiIAaqjmhxhBLFdRPXHkgDDQSy5hXWX+w0iCLbLnpidRrwjL4CdTW0zQ0X0dzvaafoDY/yHhmLKKXlfdSnihY2TkPYS+NOnbX2YuX1EKaXTbGN8PGu8rWmfwbla309/5VffADJ2GRR'),
    ('收藏纪念', 'eJyFjjEOwjAUQ38EUsYcoUfJxZDSjY0rcJXcpCAGFoaMqVTVfLsdykQGR/Lz/99m+ztLY6WeGqWurqHn0b+SaA3PhZnNAh600JkFTBbHC5QFxyNwE35X4tlJxnoxS8D9FwQIQKAIDALxCBLmqzqGpsIOptenCPv17Nq43Gv5QiwswiZBurcylfYjm/Zj3VHZav/eF6YpdGk='),
    ('音像文件', 'eJxtkLENwzAMBGmoUKkN7FG0VorA1mjaICvIGzgdC8GffyJFiqigQJ7+wZfZ7ylNNU3VBV3XAdUKF4ZmCZjCQBPGMNtiRPwK/OYI8IfwXQKnbplql26sgXOnLfySjnJi3GFL31nlW9kR9yLsWoVLJeLjtm3Q9lpC3Z6WTszNzNXZTmNiPnXLfCrby6AYrTABZuKGGcMj2h5pI2f5hh7xDx6fstq/8wFx8Xsh'),
    ('工业物资', 'eJx1kDEKAjEQRf8QcBthLyDkGja6x7HNAcTswSzSWeoNzBHSuULwOzOdwk7x4PPI5DPA6kh1fjzQgtADPWR2J4uzOzkj0rwoGzA5A7nAgnEwbpAXKVKHRRouOEtHrFsQg/7AIrpUH+YO3Rs5ZxVsk4k+mmBwUfgnTgzPK+LbRU9H7dN3470i3oJqeZeXdo/tkLRVH5O1Cg9rVawb0n79Hr/zBdtIb1E='),
    ('珠宝饰品', 'eJx1T7ENwzAMk+tBS1F90HxSv5QPnC1jX3KQR1z0gWTzYJilE3RrNRCWKYmkyFk331GxER1qbyI6Dki/iYB80PxyClzEdsS1ag3PHQJbSkzhnR9D1jKqbYLrOFcJ6e6aaLEJvKdbSBKXOmxiJVoRD5ubCF4rJhmqo4hiojpfgVKhGNWtedIOEmkuJm5zXQudNN+6t6VbNHCItw48c8iJIR/R6jlE3hNzH0XpydC+xN/6AMJOcfA='),
)


def _prepare_symbol(data: str) -> tuple[np.ndarray, np.ndarray]:
    packed = np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype=np.uint8)
    mask = np.unpackbits(packed)[:2500].reshape(50, 50).astype(bool)
    offsets = range(-3, 4)
    shifted = np.stack([np.roll(mask, (dy, dx), axis=(0, 1)) for dy in offsets for dx in offsets])
    return shifted, np.count_nonzero(shifted, axis=(1, 2))


_TEMPLATES = tuple((name, *_prepare_symbol(data)) for name, data in _SYMBOLS)


def _category(hsv: np.ndarray, x: int, y: int, x2: int, y2: int) -> str | None:
    cx, cy = (x + x2) // 2, (y + y2) // 2
    fill = float(np.median(hsv[y + 8:y + 18, x + 8:x + 18, 2]))
    roi = hsv[cy - 25:cy + 25, cx - 25:cx + 25]
    if roi.shape[:2] != (50, 50):
        return None
    mask = (roi[:, :, 2] > fill + 20) & (roi[:, :, 1] < 100)
    pixels = np.count_nonzero(mask)
    if not pixels:
        return None
    scores = []
    for name, shifted, sizes in _TEMPLATES:
        overlap = np.count_nonzero(shifted & mask, axis=(1, 2))
        scores.append((float(np.max(overlap / (pixels + sizes - overlap))), name))
    scores.sort(reverse=True)
    if scores[0][0] < .70 or scores[0][0] - scores[1][0] < .12:
        return None
    return scores[0][1]


def _board_frame(rgb):
    # The bevel surrounding the board is stable across recorded client frames.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    checks = ((265, 230, 1082, 236, 75, 130), (260, 238, 266, 917, 45, 100),
              (1082, 238, 1088, 917, 80, 145), (250, 300, 258, 800, 90, 160),
              (265, 918, 1082, 924, 60, 120))
    return all(lo <= np.median(gray[y1:y2, x1:x2]) <= hi for x1, y1, x2, y2, lo, hi in checks)


def read_board(image, *, extra_atlas=None, embedder=None) -> tuple[BoardItem, ...]:
    """Return visible clues, or () when this is not a calibrated board frame.

    This is a passive reader: a blank cell is never asserted to be empty.
    Unconfirmed dashed clues have width, height and cells set to None.
    """
    if not isinstance(image, np.ndarray) or image.shape != (1080, 1920, 3) or image.dtype != np.uint8:
        return ()
    if not _board_frame(image):
        return ()
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    crop = hsv[237:918, 267:1080]
    hue, sat, val = cv2.split(crop)
    masks = (
        ('Z', (hue < 10) & (sat > 100) & (val > 55)),
        ('S', (hue > 15) & (hue < 38) & (sat > 100) & (val > 55)),
        ('A', (hue > 125) & (hue < 160) & (sat > 100) & (val > 55)),
        ('B', (hue > 95) & (hue < 120) & (sat > 100) & (val > 55)),
        ('C', (hue > 45) & (hue < 90) & (sat > 70) & (val > 55)),
        (None, (sat < 45) & (val > 70)),
    )
    found = []
    revealed = []
    occupied = set()
    for grade, mask in masks:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            dx, dy, w, h = cv2.boundingRect(contour)
            if w < 54 or h < 54 or cv2.contourArea(contour) < 2000:
                continue
            col, row = round((dx - 3) / 67.7), round((dy - 3) / 67.8)
            width, height = round((w + 4) / 67.7), round((h + 4) / 67.8)
            if not (0 <= col < 12 and 0 <= row < 10 and width >= 1 and height >= 1 and col + width <= 12 and row + height <= 10):
                continue
            x, y = round(270 + 67.7 * col), round(240 + 67.8 * row)
            x2, y2 = round(270 + 67.7 * (col + width)) - 5, round(240 + 67.8 * (row + height)) - 5
            if abs(dx + 267 - x) > 4 or abs(dy + 237 - y) > 4 or abs(w - (x2 - x + 1)) > 5 or abs(h - (y2 - y + 1)) > 5:
                continue
            fill = float(np.median(hsv[y + 8:y + 18, x + 8:x + 18, 2]))
            v = hsv[:, :, 2]
            lines = (np.max(v[y:y + 5, x + 9:x + 54], axis=0),
                     np.max(v[y + 9:y + 54, x:x + 5], axis=1))
            coverage = min(float(np.mean(line > fill + 30)) for line in lines)
            if coverage < .55:
                # A fully revealed item has a textured colour gradient instead
                # of a bright clue border. The connected coloured background
                # must itself establish a complete grid-aligned rectangle.
                sample = np.median(hsv[y + 8:y + 18, x + 8:x + 18], axis=(0, 1))
                bounds = {
                    'S': ((15, 25), (155, 235), (145, 205)),
                    'A': ((118, 135), (90, 180), (90, 180)),
                    'B': ((105, 120), (110, 180), (100, 170)),
                    'C': ((65, 95), (70, 130), (65, 120)),
                }
                ranges = bounds.get(grade)
                if (coverage <= .20 and ranges is not None
                        and cv2.contourArea(contour) / (w * h) >= .90
                        and all(lo <= value <= hi for value, (lo, hi) in zip(sample, ranges))):
                    visible = tuple((r, c) for r in range(row, row + height) for c in range(col, col + width))
                    revealed.append(BoardItem(row, col, width, height, width * height,
                                              grade, None, visible, True, True))
                continue
            solid = coverage >= .90
            if not solid and (width != 1 or height != 1):
                continue
            visible = tuple((r, c) for r in range(row, row + height) for c in range(col, col + width))
            if occupied.intersection(visible):
                return ()
            occupied.update(visible)
            # Z artwork can retain the same bright edge as an ordinary clue.
            # Its detailed atlas features establish artwork only, not a price.
            detected_cat = _category(hsv, x, y, x2, y2)
            artwork = bool(solid and grade == 'Z' and has_z_artwork(
                image[y:y2, x:x2], width, height, extra_atlas=extra_atlas,
                embedder=(embedder if detected_cat is None else None),
            ))
            found.append(BoardItem(row, col, width if solid else None, height if solid else None,
                                   width * height if solid else None, grade,
                                   None if artwork else detected_cat, visible, solid, artwork))
    # Prefer established outline clues. Ambiguous overlaps between candidates
    # are discarded, never merged or allowed to invalidate those clues.
    for item in revealed:
        cells = set(item.visible_cells)
        if occupied.intersection(cells):
            continue
        if any(other is not item and cells.intersection(other.visible_cells) for other in revealed):
            continue
        occupied.update(cells)
        found.append(item)
    return close_enclosed_dashed_items(found)


def close_enclosed_dashed_items(
    items: tuple[BoardItem, ...] | list[BoardItem], rows: int = 10, cols: int = 12,
) -> tuple[BoardItem, ...]:
    """四面均被已确认实线轮廓或棋盘边界围死的 1×1 虚线藏品，几何闭合为 1×1 实线（禁止以虚线作墙）。"""
    solid_occupied = {cell for item in items if item.outline_confirmed for cell in item.visible_cells}
    closed: list[BoardItem] = []
    for item in items:
        if not item.outline_confirmed and len(item.visible_cells) == 1:
            r, c = item.visible_cells[0]
            enclosed = all(
                not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in solid_occupied
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            )
            if enclosed:
                closed.append(replace(item, width=1, height=1, cells=1, outline_confirmed=True))
                continue
        closed.append(item)
    return tuple(sorted(closed, key=lambda item: (item.row, item.col)))
