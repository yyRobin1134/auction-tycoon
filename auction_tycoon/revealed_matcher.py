"""Conservative visual recognition of already revealed auction items.

The bundled atlas contains only SIFT feature vectors and card attributes.
Scores are relative feature support, not calibrated probabilities.
"""
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .board import BoardItem


@dataclass(frozen=True)
class RevealedMatch:
    price: int
    category: str
    grade: str
    confidence: float


@lru_cache(maxsize=1)
def _atlas() -> tuple[np.ndarray, ...]:
    path = Path(__file__).with_name('revealed_atlas.npz')
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[name] for name in (
            'descriptors', 'positions', 'offsets', 'grades', 'categories',
            'dimensions', 'prices',
        ))


def _atlas_matches(crop: np.ndarray, grade: str, width: int, height: int,
                   min_features: int, min_matches: int) -> Iterator[tuple[str, int, int, int]]:
    try:
        all_desc, all_pos, offsets, grades, categories, dims, prices = _atlas()
    except (OSError, ValueError, KeyError):
        return
    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=.015, edgeThreshold=8)
    points, descriptors = sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), None)
    if descriptors is None or len(points) < min_features:
        return
    ids = np.flatnonzero((grades == grade) & (dims[:, 0] == width)
                         & (dims[:, 1] == height) & (dims[:, 2] == width * height))
    matcher = cv2.BFMatcher()
    for idx in ids:
        start, end = int(offsets[idx]), int(offsets[idx + 1])
        if end - start < 2:
            continue
        matches = matcher.knnMatch(descriptors, all_desc[start:end].astype(np.float32), k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
        if len(good) < min_matches:
            continue
        source = np.float32([points[m.queryIdx].pt for m in good])
        dest = np.float32([all_pos[start + m.trainIdx] for m in good])
        transform, inliers = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC,
                                                         ransacReprojThreshold=4)
        if transform is not None and inliers is not None:
            yield str(categories[idx]), int(prices[idx]), int(inliers.sum()), len(good)


def has_z_artwork(crop: np.ndarray, width: int, height: int) -> bool:
    """用图鉴特征确认实物图案。相似图案仍可能属于不同价档。"""
    if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or not crop.size
            or crop.ndim != 3 or crop.shape[2] != 3 or width < 1 or height < 1):
        return False
    return any(support >= 20 and support / total >= .72
               for _, _, support, total in _atlas_matches(crop, 'Z', width, height, min_features=20, min_matches=20))


def recognize_revealed(image: np.ndarray, item: 'BoardItem') -> RevealedMatch | None:
    """Recognize a complete board item from a normalized RGB client image.

    Return None for unrecognized, ambiguous, malformed, or incomplete input.
    A match is evidence for this image only; it is not a probability.
    """
    if (not isinstance(image, np.ndarray) or image.shape != (1080, 1920, 3)
            or image.dtype != np.uint8 or not item.revealed
            or not item.outline_confirmed or item.grade not in ('Z', 'S', 'A', 'B', 'C')
            or not all(type(v) is int for v in (item.row, item.col, item.width, item.height, item.cells))
            or item.width < 1 or item.height < 1 or item.cells != item.width * item.height
            or item.row < 0 or item.col < 0 or item.row + item.height > 10
            or item.col + item.width > 12):
        return None
    x, y = round(270 + item.col * 67.7), round(240 + item.row * 67.8)
    x2 = round(270 + (item.col + item.width) * 67.7) - 5
    y2 = round(240 + (item.row + item.height) * 67.8) - 5
    crop = image[y:y2, x:x2]
    # Independently reject clue tiles, even if a caller accidentally marks
    # one as revealed. Their icons and borders can match atlas features.
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sample = np.median(hsv[8:18, 8:18], axis=(0, 1))
    bounds = {
        'S': ((15, 25), (155, 235), (145, 205)),
        'A': ((118, 135), (90, 180), (90, 180)),
        'B': ((105, 120), (110, 180), (100, 170)),
        'C': ((65, 95), (70, 130), (65, 120)),
    }
    ranges = bounds.get(item.grade)
    if ranges is None or not all(lo <= value <= hi for value, (lo, hi) in zip(sample, ranges)):
        return None
    value = hsv[:, :, 2]
    edges = (np.max(value[:5, 9:54], axis=0), np.max(value[9:54, :5], axis=1))
    if min(float(np.mean(edge > sample[2] + 30)) for edge in edges) > .20:
        return None
    scores: dict[tuple[str, int], tuple[int, int]] = {}
    matches = _atlas_matches(crop, item.grade, item.width, item.height, min_features=10, min_matches=3)
    for category, price, support, total in matches:
        key = (category, price)
        candidate = (support, total)
        if candidate > scores.get(key, (0, 0)):
            scores[key] = candidate
    if not scores:
        return None
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    (category, price), (support, total) = ordered[0]
    rival = ordered[1][1][0] if len(ordered) > 1 else 0
    if (support < 10 or support / total < .72 or support < 2.1 * rival
            or support - rival < 5 or (item.category is not None and item.category != category)):
        return None
    return RevealedMatch(price, category, item.grade, support / total)
