"""Geometric verification against local game catalog features."""

from dataclasses import dataclass

import cv2
import numpy as np

from .revealed_matcher import _atlas


@dataclass(frozen=True)
class CatalogGeometryMatch:
    category: str
    price: int
    support: int
    matches: int
    rival_support: int


def _query_features(image: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=.015, edgeThreshold=8)
    found = []
    for scale in (.75, 1., 2.):
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        points, descriptors = sift.detectAndCompute(cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY), None)
        if descriptors is not None and len(points) >= 2:
            raw_points = np.asarray([p.pt for p in points], dtype=np.float32) / scale
            found.append((raw_points, descriptors))
    return found


def _correspondences(matcher, query, reference):
    forward = [pair[0] for pair in matcher.knnMatch(query, reference, k=2)
               if len(pair) == 2 and pair[0].distance < .85 * pair[1].distance]
    reverse = {(pair[0].trainIdx, pair[0].queryIdx) for pair in matcher.knnMatch(reference, query, k=2)
               if len(pair) == 2 and pair[0].distance < .85 * pair[1].distance}
    return [item for item in forward if (item.queryIdx, item.trainIdx) in reverse]


def _support(source, target):
    transform, inliers = cv2.estimateAffine2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=4)
    if transform is None or inliers is None or not np.isfinite(transform).all():
        return 0
    scaling = transform[:, :2]
    major, minor = np.linalg.svd(scaling, compute_uv=False)
    if minor < .25 or major > 4 or major > 3 * minor or np.linalg.det(scaling) <= 0:
        return 0
    picked = inliers.ravel() != 0
    if picked.sum() < 4 or np.ptp(source[picked], axis=0).min() < 6 or np.ptp(target[picked], axis=0).min() < 6:
        return 0
    return int(picked.sum())


def _unique_points(matches):
    # Adjacent extrema and orientations cannot count as independent correspondences.
    source, target = [], []
    for _, q, r in sorted(matches, key=lambda item: item[0]):
        if (any(float((q - p) @ (q - p)) < 4 for p in source)
                or any(float((r - p) @ (r - p)) < 4 for p in target)):
            continue
        source.append(q)
        target.append(r)
    return np.asarray(source, dtype=np.float32), np.asarray(target, dtype=np.float32)


def _match_geometry(image: np.ndarray, grade: str, width: int, height: int) -> CatalogGeometryMatch | None:
    try:
        desc, points, offsets, grades, categories, dims, prices = _atlas()
    except (OSError, ValueError, KeyError):
        return None
    compatible = (grades == grade) & (((dims[:, 0] == width) & (dims[:, 1] == height))
                                     | ((dims[:, 0] == height) & (dims[:, 1] == width)))
    indices = np.flatnonzero(compatible)
    if not indices.size:
        return None
    queries = _query_features(image)
    if not queries:
        return None
    matcher = cv2.BFMatcher()
    scores = {}
    for index in indices:
        lo, hi = offsets[index:index + 2]
        if hi - lo < 4:
            continue
        reference = desc[lo:hi].astype(np.float32)
        matches = [(item.distance, query_points[item.queryIdx], points[lo + item.trainIdx])
                   for query_points, query_desc in queries
                   for item in _correspondences(matcher, query_desc, reference)]
        source, target = _unique_points(matches)
        if len(source) < 4:
            continue
        support = _support(source, target)
        key = str(categories[index]), int(prices[index])
        scores[key] = max(scores.get(key, (0, 0)), (support, len(source)))
    if not scores:
        return None
    key, (support, total) = max(scores.items(), key=lambda entry: entry[1])
    rival = max((value[0] for candidate, value in scores.items() if candidate != key), default=0)
    if support >= 8 and support / total >= .60 and support >= 1.8 * rival and support - rival >= 4:
        return CatalogGeometryMatch(*key, support, total, rival)
    return None


def verify_catalog_geometry(image: np.ndarray, grade: str, width: int, height: int) -> CatalogGeometryMatch | None:
    if min(image.shape[:2]) < 8:
        return None
    original = _match_geometry(image, grade, width, height)
    if original is not None:
        return original
    # A grid boundary can land one pixel inside the neighboring cell. Keep the
    # same geometric thresholds and require agreement across distinct crops.
    matches = []
    for crop in (image[1:, :], image[:, 1:], image[1:, 1:], image[2:, 2:],
                 image[1:-1, 1:-1], image[2:-2, 2:-2]):
        match = _match_geometry(crop, grade, width, height)
        if match is not None:
            if matches and (match.category, match.price) != (matches[0].category, matches[0].price):
                return None
            matches.append(match)
    return max(matches, key=lambda m: m.support) if len(matches) >= 2 else None
