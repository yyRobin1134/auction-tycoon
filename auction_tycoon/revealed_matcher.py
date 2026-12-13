"""Conservative visual recognition of already revealed auction items.

The bundled atlas contains only SIFT feature vectors and card attributes.
Scores are relative feature support, not calibrated probabilities.
"""
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .reviewed_labels import load_reviewed_crop_labels

if TYPE_CHECKING:
    from .board import BoardItem


CropReference = tuple[Path, str, str, int, int, int]


@dataclass(frozen=True)
class RevealedMatch:
    price: int
    category: str
    grade: str
    confidence: float


@dataclass(frozen=True)
class IncrementalAtlas:
    """由零残差结算验证裁图增量编译而成的局内 SIFT 特征库。"""
    descriptors: np.ndarray
    positions: np.ndarray
    offsets: np.ndarray
    grades: np.ndarray
    categories: np.ndarray
    dimensions: np.ndarray
    prices: np.ndarray
    manifest_sig: str
    source_paths: np.ndarray


@lru_cache(maxsize=1)
def _atlas() -> tuple[np.ndarray, ...]:
    path = Path(__file__).with_name('revealed_atlas.npz')
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[name] for name in (
            'descriptors', 'positions', 'offsets', 'grades', 'categories',
            'dimensions', 'prices',
        ))


def _match_atlas_arrays(
    crop: np.ndarray,
    arrays: tuple[np.ndarray, ...],
    grade: str,
    width: int,
    height: int,
    min_features: int,
    min_matches: int,
) -> Iterator[tuple[str, int, int, int]]:
    all_desc, all_pos, offsets, grades, categories, dims, prices = arrays
    if len(grades) == 0:
        return
    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=.015, edgeThreshold=8)
    points, descriptors = sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), None)
    if descriptors is None or len(points) < min_features:
        return
    ids = np.flatnonzero((grades == grade) & (dims[:, 0] == width)
                         & (dims[:, 1] == height) & (dims[:, 2] == width * height))
    if len(ids) == 0:
        return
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
        if transform is None or inliers is None or not np.isfinite(transform).all():
            continue
        # Multiple descriptor orientations can land on one template pixel.
        # Require independent locations before accepting the fitted transform.
        if np.linalg.norm(transform[:, 0]) < .25:
            continue
        seen_source, seen_dest = set(), set()
        for i in sorted(np.flatnonzero(inliers.ravel()), key=lambda j: good[j].distance):
            q, t = tuple(np.rint(source[i])), tuple(np.rint(dest[i]))
            if q not in seen_source and t not in seen_dest:
                seen_source.add(q)
                seen_dest.add(t)
        support = len(seen_source)
        if support >= max(3, min_matches):
            yield str(categories[idx]), int(prices[idx]), support, len(good)


def _atlas_matches(crop: np.ndarray, grade: str, width: int, height: int,
                   min_features: int, min_matches: int) -> Iterator[tuple[str, int, int, int]]:
    try:
        arrays = _atlas()
    except (OSError, ValueError, KeyError):
        return
    yield from _match_atlas_arrays(crop, arrays, grade, width, height, min_features, min_matches)


def collect_reconciled_crops(
    data_dir: Path | None, *, apply_reviews: bool = True,
) -> tuple[CropReference, ...]:
    """Return crop paths and effective labels. A reviewed cell can veto or replace its archival label."""
    if data_dir is None:
        return ()
    dataset_path = data_dir / 'settlements' / 'dataset.jsonl'
    crops_root = data_dir / 'crops'
    if not dataset_path.is_file() or not crops_root.is_dir():
        return ()
    entries: list[CropReference] = []
    seen_paths: set[Path] = set()
    seen_reviewed_cells = set()
    try:
        lines = dataset_path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return ()
    reviews = load_reviewed_crop_labels(data_dir) if apply_reviews else {}
    # Each append for a stamp replaces the whole settlement, including failures
    # and removed cells. Filtering first would resurrect older crop labels.
    latest = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        stamp = str(row.get('stamp') or '')
        if stamp:
            latest[stamp] = row
    for stamp, row in latest.items():
        residual = row.get('residual')
        if row.get('reconciled') is not True or type(residual) not in (int, float) or residual != 0:
            continue
        for item in row.get('items') or ():
            grade = item.get('grade')
            category = item.get('category')
            price = item.get('price')
            w = item.get('width')
            h = item.get('height')
            if grade not in ('Z', 'S', 'A', 'B', 'C') or not category or not price or not w or not h:
                continue
            cell = stamp, item['row'], item['col']
            if cell in reviews:
                label = reviews[cell]
                if label is None or label[2:4] != (int(w), int(h)) or cell in seen_reviewed_cells:
                    continue
            else:
                if item.get('ambiguous'):
                    continue
                label = grade, category, int(w), int(h), int(price)
            tag = f'{grade}_{category}_{w}x{h}_{price}'
            crop_path = crops_root / tag / f'{stamp}_r{cell[1]}c{cell[2]}.png'
            if crop_path.is_file() and crop_path not in seen_paths:
                seen_paths.add(crop_path)
                if cell in reviews:
                    seen_reviewed_cells.add(cell)
                entries.append((crop_path, *label))
    return tuple(entries)


def load_incremental_atlas(data_dir: Path | None, *, rebuild: bool = False) -> IncrementalAtlas | None:
    """加载或增量构建基于零残差结算裁图的局内 SIFT 特征库（缓存至 crops/incremental_atlas.npz）。"""
    try:
        entries = collect_reconciled_crops(data_dir)
    except (OSError, ValueError):
        # An unreadable review cannot safely resurrect rejected labels from an old cache.
        return None
    if not entries or data_dir is None:
        return None
    cache_path = data_dir / 'crops' / 'incremental_atlas.npz'
    sig_items = []
    available = []
    for crop_path, *label in entries:
        try:
            st = crop_path.stat()
        except OSError:
            continue
        sig_items.append([f'{crop_path.parent.name}/{crop_path.name}', st.st_size, st.st_mtime_ns, *label])
        available.append((crop_path, *label))
    sig = json.dumps(sig_items, ensure_ascii=False, sort_keys=True)
    if not rebuild and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if str(data['manifest_sig'].item()) == sig:
                    return IncrementalAtlas(
                        data['descriptors'], data['positions'], data['offsets'],
                        data['grades'], data['categories'], data['dimensions'],
                        data['prices'], sig, data['source_paths'],
                    )
        except (OSError, ValueError, KeyError):
            pass

    atlas = _build_incremental_atlas(available, sig)
    if atlas is None:
        return None
    staging = None
    try:
        with NamedTemporaryFile(dir=cache_path.parent, suffix='.npz', delete=False) as stream:
            staging = Path(stream.name)
            np.savez(stream, **vars(atlas))
        staging.replace(cache_path)
    except OSError:
        # If another reader holds the previous file, this run can still use the rebuilt atlas.
        pass
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
    return atlas


def _build_incremental_atlas(
    entries: Iterable[CropReference], sig: str = '',
) -> IncrementalAtlas | None:
    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=.015, edgeThreshold=8)
    descs: list[np.ndarray] = []
    poss: list[np.ndarray] = []
    offsets = [0]
    grades: list[str] = []
    categories: list[str] = []
    dims: list[tuple[int, int, int]] = []
    prices: list[int] = []
    source_paths: list[str] = []
    for crop_path, grade, cat, w, h, price in entries:
        try:
            buf = np.frombuffer(crop_path.read_bytes(), np.uint8)
        except OSError:
            continue
        if not buf.size:
            continue
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        norm_w, norm_h = max(16, round(w * 67.7) - 5), max(16, round(h * 67.8) - 5)
        resized = cv2.resize(rgb, (norm_w, norm_h), interpolation=cv2.INTER_CUBIC)
        pts, desc = sift.detectAndCompute(cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY), None)
        if desc is None or len(pts) < 4:
            continue
        descs.append(desc.astype(np.float32))
        poss.append(np.array([p.pt for p in pts], dtype=np.float32))
        offsets.append(offsets[-1] + len(pts))
        grades.append(grade)
        categories.append(cat)
        dims.append((w, h, w * h))
        prices.append(price)
        source_paths.append(f'{crop_path.parent.name}/{crop_path.name}')

    if not grades:
        return None
    all_desc = np.vstack(descs)
    all_pos = np.vstack(poss)
    arr_offsets = np.array(offsets, dtype=np.int32)
    arr_grades = np.array(grades, dtype=object).astype('U2')
    arr_cats = np.array(categories, dtype='U16')
    arr_dims = np.array(dims, dtype=np.int32)
    arr_prices = np.array(prices, dtype=np.int64)
    return IncrementalAtlas(all_desc, all_pos, arr_offsets, arr_grades, arr_cats, arr_dims, arr_prices, sig,
                            np.asarray(source_paths, dtype=str))


def _extra_atlas_matches(
    crop: np.ndarray, grade: str, width: int, height: int,
    min_features: int, min_matches: int, extra_atlas: IncrementalAtlas | None,
) -> Iterator[tuple[str, int, int, int]]:
    if extra_atlas is None:
        return
    arrays = (
        extra_atlas.descriptors, extra_atlas.positions, extra_atlas.offsets,
        extra_atlas.grades, extra_atlas.categories, extra_atlas.dimensions, extra_atlas.prices,
    )
    yield from _match_atlas_arrays(crop, arrays, grade, width, height, min_features, min_matches)


def has_z_artwork(crop: np.ndarray, width: int, height: int, *, extra_atlas: IncrementalAtlas | None = None,
                  embedder=None) -> bool:
    """用图鉴、增量特征与严阈值嵌入确认 Z 级实物图案；1–2 格小 Z 放宽 SIFT 门槛至 12 内点。"""
    if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or not crop.size
            or crop.ndim != 3 or crop.shape[2] != 3 or width < 1 or height < 1):
        return False
    req = 12 if width * height <= 2 else 20
    if any(support >= req and support / total >= .72
           for _, _, support, total in _atlas_matches(crop, 'Z', width, height, min_features=req, min_matches=req)):
        return True
    if extra_atlas is not None and any(
        support >= req and support / total >= .72
        for _, _, support, total in _extra_atlas_matches(
            crop, 'Z', width, height, min_features=req, min_matches=req, extra_atlas=extra_atlas,
        )
    ):
        return True
    if embedder is not None:
        emb_crop = crop[6:-6, 6:-6] if min(crop.shape[:2]) > 36 else crop
        if embedder.match_crop(emb_crop, 'Z', width, height, min_similarity=0.84, min_margin=0.20) is not None:
            return True
    return False


def recognize_revealed(
    image: np.ndarray, item: 'BoardItem', *, multiscale: bool = True, extra_atlas: IncrementalAtlas | None = None, embedder=None,
) -> RevealedMatch | None:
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
    value = hsv[:, :, 2]
    edges = (np.max(value[:5, 9:54], axis=0), np.max(value[9:54, :5], axis=1))
    bright_edge = min(float(np.mean(edge > sample[2] + 30)) for edge in edges) > .20
    if item.grade == 'Z':
        z_bg = ((sample[0] <= 12 or sample[0] >= 168) and 130 <= sample[1] <= 255 and 100 <= sample[2] <= 235)
        if not z_bg or (bright_edge and not has_z_artwork(
            crop, item.width, item.height, extra_atlas=extra_atlas,
            embedder=(embedder if item.category is None else None),
        )):
            return None
    else:
        bounds = {
            'S': ((15, 25), (155, 235), (145, 205)),
            'A': ((118, 135), (90, 180), (90, 180)),
            'B': ((105, 120), (110, 180), (100, 170)),
            'C': ((65, 95), (70, 130), (65, 120)),
        }
        ranges = bounds.get(item.grade)
        if ranges is None or not all(lo <= v <= hi for v, (lo, hi) in zip(sample, ranges)) or bright_edge:
            return None
    scores: dict[tuple[str, int], tuple[int, int]] = {}
    matches = list(_atlas_matches(crop, item.grade, item.width, item.height, min_features=10, min_matches=3))
    if extra_atlas is not None:
        matches.extend(_extra_atlas_matches(
            crop, item.grade, item.width, item.height, min_features=10, min_matches=3, extra_atlas=extra_atlas,
        ))
    for category, price, support, total in matches:
        key = (category, price)
        candidate = (support, total)
        if candidate > scores.get(key, (0, 0)):
            scores[key] = candidate
    fallback = None
    if scores:
        ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        (category, price), (support, total) = ordered[0]
        rival = ordered[1][1][0] if len(ordered) > 1 else 0
        if (support >= 10 and support / total >= .72 and support >= 2.1 * rival
                and support - rival >= 5 and (item.category is None or item.category == category)):
            return RevealedMatch(price, category, item.grade, support / total)
        # Small revealed artwork may have too few native SIFT locations.
        # Recheck the same identity at a different scale, never a category icon.
        eligible = (item.grade in ('A', 'B', 'C') and support >= 8 and support / total >= .55)
        if item.grade == 'S':
            eligible = support >= 15 and support / total >= .60 and support >= 3 * rival
        if (multiscale and eligible
                and support >= 2.1 * rival and support - rival >= 5
                and (item.category is None or item.category == category)):
            enlarged = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
            second = sorted(_atlas_matches(enlarged, item.grade, item.width, item.height,
                                          min_features=10, min_matches=3), key=lambda r: -r[2])
            if second and second[0][:2] == (category, price):
                hits, count = second[0][2:]
                competing = max((r[2] for r in second if r[:2] != (category, price)), default=0)
                strong = hits >= 20 and hits / count >= .60 and hits >= 3 * competing
                if (hits >= 12 and hits >= 2.1 * competing and hits - competing >= 5
                        and hits / count >= .50 and (item.grade != 'S' or strong)):
                    fallback = RevealedMatch(price, category, item.grade, min(support / total, hits / count))
    if embedder is not None:
        # 带亮边的 Z 级实物裁掉外圈 6px 发光框，与图鉴卡一致聚焦中心图案本体。
        emb_crop = crop[6:-6, 6:-6] if (item.grade == 'Z' and bright_edge and min(crop.shape[:2]) > 36) else crop
        emb = embedder.match_crop(emb_crop, item.grade, item.width, item.height, category=item.category,
                                  min_similarity=0.84, min_margin=0.20)
        if emb is not None:
            return RevealedMatch(emb.price, emb.category, emb.grade, emb.similarity)
    return fallback
