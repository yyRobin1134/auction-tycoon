"""轻量化本地小 AI 运行时推理器（纯 onnxruntime + numpy + cv2，支持 CUDA/DirectML GPU 与 CPU 自动回退）。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .record_version import asset_revision
from .strategy import BOARD_CAPACITY, Evidence

if TYPE_CHECKING:
    from .board import BoardItem
    from .facts import Fact
    from .valuation import BoardValue, ScenarioDistribution

try:
    import onnxruntime as _ort
except ImportError:
    _ort = None


FEATURE_NAMES: tuple[str, ...] = (
    'log_p50',
    'p10_ratio',
    'p25_ratio',
    'p80_ratio',
    'p90_ratio',
    'std_ratio',
    'supported_ratio',
    'floor_ratio',
    'unseen_ratio',
    'coverage_ratio',
    'solid_ratio',
    'inferred_ratio',
    'z_cells_ratio',
    's_cells_ratio',
    'a_cells_ratio',
    'unseen_z_prob',
    'unseen_z_ratio',
    'density_norm',
    'complete_cats_norm',
    'facts_norm',
    'has_display',
    'disp_low_ratio',
    'disp_high_ratio',
)
R2_DELTA_LIMIT = 0.22
R2_FEATURE_REVISION = 'rich_display_v2'
R2_FEATURE_NAMES = FEATURE_NAMES + (
    'risk_prediction_ratio', 'risk_bid_ratio', 'z_value_ratio', 's_value_ratio', 'seen_z_count',
    's_value_per_cell', 'premium_spread_ratio', 'unseen_density_ratio', 'accounted_grades_ratio',
)


def residual_trust(dist: ScenarioDistribution) -> tuple[float, float]:
    """Return positive and negative residual weights from the visible board."""
    coverage = min(1.0, max(0.35, (dist.cells - 20) / 45.0))
    multiple_z = sum(item.grade == 'Z' for item in dist.sampled) >= 2
    positive = coverage * (0.65 if dist.inferred >= 4 else 1.0)
    negative = coverage * (0.65 if multiple_z else 1.0)
    single, joint = dist.premium_range, dist.premium_joint_range
    if ((single is not None and single[3] - single[2] >= 1_500_000)
            or (joint is not None and joint[1] - joint[0] >= 1_500_000)):
        positive = min(positive, 0.50)
    closed = dist.cells >= 85 and len(dist.complete_categories) + len(dist.complete_grades) >= 3
    if not closed and dist.inferred <= 1 and dist.priced:
        projected = float(dist.weights @ dist.projected)
        unseen = float(dist.weights @ (dist.projected - dist.modeled))
        closed = projected > 0 and unseen / projected < 0.08
    trust = 0.45 if closed else 1.0
    return positive * trust, negative * trust


def select_ort_providers() -> list[str]:
    """按性能优先返回 ONNX Runtime 执行后端：CUDA -> DirectML -> CPU。"""
    if _ort is None:
        return []
    available = set(_ort.get_available_providers())
    ordered = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider') if p in available]
    return ordered or ['CPUExecutionProvider']


def _create_session(model_path: Path):
    if _ort is None or not model_path.is_file():
        return None, None
    providers = select_ort_providers()
    opts = _ort.SessionOptions()
    opts.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        sess = _ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        active = sess.get_providers()[0] if sess.get_providers() else providers[-1]
        return sess, active
    except Exception:
        try:
            sess = _ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
            return sess, 'CPUExecutionProvider'
        except Exception:
            return None, None


def extract_board_features(
    dist: 'ScenarioDistribution',
    board_value: 'BoardValue',
    display_range: tuple[int, int] | None = None,
    facts_count: int = 0,
) -> np.ndarray:
    """从情景分布和盘面汇总提取固定 23 维归一化特征向量（供 R2 残差校准微模型使用）。"""
    weights = dist.weights
    total_w = float(weights.sum())
    probs = weights / (total_w or 1.0)
    proj = dist.projected
    order = np.argsort(proj)
    cdf = np.cumsum(probs[order])
    def _q(pct: float) -> float:
        idx = min(len(order) - 1, int(np.searchsorted(cdf, pct)))
        return float(proj[order[idx]])

    p10, p25, p50, p80, p90 = _q(0.10), _q(0.25), _q(0.50), _q(0.80), _q(0.90)
    scale = max(p50, 100_000.0)
    mean_v = float(np.sum(proj * probs))
    std_v = float(np.sqrt(np.sum(((proj - mean_v) ** 2) * probs)))
    if dist.item_cells.size and total_w > 0:
        # Include inferred dimensions of visible dashed items, with the same scenario weights as the estimate.
        gmap = {grade: float(((dist.item_cells * (dist.qualities == grade)).sum(axis=1)) @ probs)
                for grade in ('Z', 'S', 'A')}
    else:
        gmap = dict(board_value.grade_cells)
    solid_cells = float(sum(item.cells or 0 for item in dist.sampled if item.cells is not None))
    unseen_med = float(board_value.unseen_cell_value_median or 0)
    unseen_z_prob = float(np.sum((dist.unseen_z_count > 0) * probs))
    unseen_z_mean = float(np.sum(dist.unseen_z_price * probs))
    sup = float(board_value.supported_prediction or board_value.low or 0)
    has_disp = 1.0 if display_range is not None else 0.0
    d_low = float(display_range[0]) / scale if display_range else p25 / scale
    d_high = float(display_range[1]) / scale if display_range else p80 / scale

    return np.array([
        float(np.log1p(scale / 1_000_000.0)),
        p10 / scale,
        p25 / scale,
        p80 / scale,
        p90 / scale,
        min(2.0, std_v / scale),
        sup / scale,
        float(dist.floor) / scale,
        unseen_med / scale,
        min(1.0, float(dist.cells) / BOARD_CAPACITY),
        min(1.0, solid_cells / BOARD_CAPACITY),
        min(1.0, float(dist.inferred) / 20.0),
        min(1.0, float(gmap.get('Z', 0)) / 30.0),
        min(1.0, float(gmap.get('S', 0)) / 80.0),
        min(1.0, float(gmap.get('A', 0)) / 80.0),
        unseen_z_prob,
        min(2.0, unseen_z_mean / scale),
        min(3.0, float(dist.non_z_density) / 100_000.0),
        min(1.0, float(len(dist.complete_categories)) / 6.0),
        min(1.0, float(facts_count) / 12.0),
        has_disp,
        min(3.0, d_low),
        min(5.0, d_high),
    ], dtype=np.float32)


def extract_r2_features(
    dist: ScenarioDistribution, board: BoardValue, display_range: tuple[int, int] | None,
    facts_count: int, risk_evidence: Evidence | None,
) -> np.ndarray:
    features = extract_board_features(dist, board, display_range, facts_count)
    weights = dist.weights / (float(dist.weights.sum()) or 1.0)
    scale = max(100_000, board.prediction or 0)
    s_mask, z_mask = dist.qualities == 'S', dist.qualities == 'Z'
    z_value = float((z_mask * dist.corrected).sum(axis=1) @ weights) / scale
    s_value = float((s_mask * dist.corrected).sum(axis=1) @ weights) / scale
    s_cells = float((s_mask * dist.item_cells).sum(axis=1) @ weights)
    single, joint = dist.premium_range, dist.premium_joint_range
    spread = max(single[3] - single[2] if single else 0, joint[1] - joint[0] if joint else 0)
    risk_prediction = risk_evidence.board_prediction if risk_evidence else board.prediction
    risk_bid = risk_evidence.board_bid_value if risk_evidence else board.bid_value
    return np.concatenate((features, [
        (risk_prediction or 0) / scale, (risk_bid or 0) / scale, z_value, s_value,
        sum(item.grade == 'Z' for item in dist.sampled) / 4, s_value / max(1, s_cells) * 25,
        spread / scale, dist.non_z_density / 75_000, len(dist.accounted_grades) / 5,
    ]))


def preprocess_crop_tensor(rgb_crops: list[np.ndarray], size: int = 64) -> np.ndarray:
    """保持主体宽高比将任意尺寸 RGB 裁图居中截取并缩放到 NCHW float32 模型输入张量。"""
    batch = np.empty((len(rgb_crops), 3, size, size), dtype=np.float32)
    for i, img in enumerate(rgb_crops):
        h, w = img.shape[:2]
        short = min(h, w)
        cap = max(short, round(short * 1.15))
        th, tw = min(h, cap), min(w, cap)
        y0 = (h - th) // 2
        x0 = (w - tw) // 2
        cropped = img[y0:y0 + th, x0:x0 + tw]
        interp = cv2.INTER_AREA if min(th, tw) >= size else cv2.INTER_CUBIC
        resized = cv2.resize(cropped, (size, size), interpolation=interp)
        batch[i] = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    return batch


@dataclass(frozen=True)
class EmbeddingMatch:
    price: int
    category: str
    grade: str
    similarity: float
    margin: float


class OnnxItemEmbedder:
    """R1 轻量 CNN 藏品贴图向量检索器（作为 SIFT 低纹理场景的双轨补充/复核）。"""

    def __init__(self, session, provider: str, proto_path: Path) -> None:
        self._sess = session
        self.provider = provider
        self._input_name = session.get_inputs()[0].name
        with np.load(proto_path, allow_pickle=False) as data:
            self.embeddings = data['embeddings'].astype(np.float32)
            self.grades = data['grades']
            self.categories = data['categories']
            self.dimensions = data['dimensions'].astype(np.int32)
            self.prices = data['prices'].astype(np.int64)
        self._emb_dim = int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 64

    def embed_batch(self, rgb_crops: list[np.ndarray]) -> np.ndarray:
        if not rgb_crops:
            return np.zeros((0, self._emb_dim), dtype=np.float32)
        tensor = preprocess_crop_tensor(rgb_crops, size=64)
        out = self._sess.run(None, {self._input_name: tensor})[0].astype(np.float32)
        norms = np.maximum(1e-6, np.linalg.norm(out, axis=1, keepdims=True))
        return out / norms

    def match_crop(
        self,
        crop: np.ndarray,
        grade: str,
        width: int,
        height: int,
        *,
        category: str | None = None,
        min_similarity: float = 0.88,
        min_margin: float = 0.08,
    ) -> EmbeddingMatch | None:
        if crop is None or not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.size == 0:
            return None
        dim_specs: list[tuple[np.ndarray, int, int]] = [
            (crop, width, height),
            (cv2.rotate(crop, cv2.ROTATE_180), width, height),
            (cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE), height, width),
            (cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE), height, width),
        ]
        active_specs: list[tuple[np.ndarray, np.ndarray]] = []
        for view_img, cw, ch in dim_specs:
            mask = (self.grades == grade) & (self.dimensions[:, 0] == cw) & (self.dimensions[:, 1] == ch)
            if category is not None:
                mask &= (self.categories == category)
            ids = np.flatnonzero(mask)
            if ids.size > 0:
                active_specs.append((view_img, ids))
        if not active_specs:
            return None
        vecs = self.embed_batch([spec[0] for spec in active_specs])
        by_key: dict[tuple[str, int], float] = {}
        for (_, ids), vec in zip(active_specs, vecs):
            sims = self.embeddings[ids] @ vec
            for idx, sim in zip(ids, sims):
                key = (str(self.categories[idx]), int(self.prices[idx]))
                s_val = float(sim)
                if s_val > by_key.get(key, -1.0):
                    by_key[key] = s_val
        ordered = sorted(by_key.items(), key=lambda pair: pair[1], reverse=True)
        (best_cat, best_price), best_sim = ordered[0]
        second_sim = ordered[1][1] if len(ordered) > 1 else 0.0
        margin = best_sim - second_sim
        if best_sim < min_similarity or margin < min_margin:
            return None
        return EmbeddingMatch(best_price, best_cat, grade, round(best_sim, 4), round(margin, 4))


class OnnxTabularRegressor:
    """R2 残差校准 / R3 对手比率预测的亚毫秒纯 CPU ONNX 推理封装。"""

    def __init__(self, session, provider: str, mean: np.ndarray, std: np.ndarray, out_clip: tuple[float, float]) -> None:
        self._sess = session
        self.provider = provider
        self._input_name = session.get_inputs()[0].name
        self._mean = mean.astype(np.float32)
        self._std = np.maximum(1e-6, std).astype(np.float32)
        self._clip = out_clip

    def predict(self, features: np.ndarray) -> float:
        x = ((features.astype(np.float32) - self._mean) / self._std)[None, :]
        val = float(self._sess.run(None, {self._input_name: x})[0].reshape(-1)[0])
        return max(self._clip[0], min(self._clip[1], val))


@dataclass(frozen=True)
class LocalAiBundle:
    """本地导出 ONNX 微模型统一加载入口；缺失依赖或未达样本门槛时安全退化为 None。"""
    embedder: OnnxItemEmbedder | None = None
    residual_calibrator: OnnxTabularRegressor | None = None
    rival_predictor: OnnxTabularRegressor | None = None
    meta: dict | None = None
    # Loaded from the same directory as the R2 model, independent of train_report selection.
    r2_meta: dict | None = None
    asset_revisions: dict | None = None

    @classmethod
    def load(cls, data_dir: Path | None, *, allow_bundled: bool = True) -> 'LocalAiBundle':
        if _ort is None:
            return cls()
        candidates: list[Path] = []
        if data_dir is not None and (data_dir / 'ml').is_dir():
            candidates.append(data_dir / 'ml')
        pkg_ml = Path(__file__).with_name('ml')
        if allow_bundled and pkg_ml.is_dir() and pkg_ml not in candidates:
            candidates.append(pkg_ml)
        if not candidates:
            return cls()

        def _pick(*names: str) -> Path | None:
            return next((d for d in candidates if all((d / n).is_file() for n in names)), None)

        meta: dict | None = None
        if (meta_dir := _pick('train_report.json')) is not None:
            try:
                meta = json.loads((meta_dir / 'train_report.json').read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                meta = None

        embedder = None
        revisions = {}
        if (emb_dir := _pick('item_embedder.onnx', 'item_embeddings.npz')) is not None:
            sess, prov = _create_session(emb_dir / 'item_embedder.onnx')
            if sess is not None and prov is not None:
                embedder = OnnxItemEmbedder(sess, prov, emb_dir / 'item_embeddings.npz')
                for name in ('item_embedder.onnx', 'item_embeddings.npz'):
                    revisions[name] = asset_revision(emb_dir / name)

        calibrator = None
        r2_meta: dict | None = None
        for cal_dir in candidates:
            model_file = cal_dir / 'residual_calibrator.onnx'
            meta_file = cal_dir / 'residual_calibrator_meta.json'
            if not model_file.is_file() or not meta_file.is_file():
                continue
            try:
                cmeta = json.loads(meta_file.read_text(encoding='utf-8'))
                if (cmeta.get('feature_revision') != R2_FEATURE_REVISION
                        or cmeta.get('features') != list(R2_FEATURE_NAMES)):
                    continue
                # 表格微模型按 R5 策略固定放 CPU，避免 <1ms 推理被显存传输拖慢。
                sess = _ort.InferenceSession(str(model_file), providers=['CPUExecutionProvider'])
                calibrator = OnnxTabularRegressor(
                    sess, 'CPUExecutionProvider',
                    np.asarray(cmeta['mean'], dtype=np.float32),
                    np.asarray(cmeta['std'], dtype=np.float32),
                    (-R2_DELTA_LIMIT, R2_DELTA_LIMIT),
                )
                r2_meta = cmeta
                for path in (model_file, meta_file):
                    revisions[path.name] = asset_revision(path)
                break
            except Exception:
                calibrator = None

        rival_pred = None
        if (riv_dir := _pick('rival_predictor.onnx', 'rival_predictor_meta.json')) is not None:
            try:
                rmeta = json.loads((riv_dir / 'rival_predictor_meta.json').read_text(encoding='utf-8'))
                sess = _ort.InferenceSession(str(riv_dir / 'rival_predictor.onnx'), providers=['CPUExecutionProvider'])
                rival_pred = OnnxTabularRegressor(
                    sess, 'CPUExecutionProvider',
                    np.asarray(rmeta['mean'], dtype=np.float32),
                    np.asarray(rmeta['std'], dtype=np.float32),
                    (0.65, 1.35),
                )
                for name in ('rival_predictor.onnx', 'rival_predictor_meta.json'):
                    revisions[name] = asset_revision(riv_dir / name)
            except Exception:
                rival_pred = None

        return cls(embedder, calibrator, rival_pred, meta, r2_meta, revisions)


def calibrated_display_prediction(
    evidence: Evidence, board: BoardValue, dist: ScenarioDistribution | None,
    known_facts: tuple[Fact, ...], local_ai: LocalAiBundle | None,
    *, risk_evidence: Evidence | None = None,
) -> tuple[int | None, bool]:
    """Apply gated R2 only to a temporary reporting estimate; decision evidence stays untouched."""
    estimate = evidence.estimate()
    if estimate is None:
        return None, False
    risk_estimate = risk_evidence.estimate() if risk_evidence is not None else None
    risk_floor = max(risk_estimate[0], risk_evidence.bid_value() or 0) if risk_estimate else 0
    raw = max(estimate[1], risk_floor)
    model = getattr(local_ai, 'residual_calibrator', None)
    # A loaded model carries its own metadata; legacy/mocked bundles may only
    # provide the aggregate report and retain the old gate contract.
    gate = getattr(local_ai, 'r2_meta', None)
    if gate is None:
        metadata = getattr(local_ai, 'meta', None)
        gate = metadata.get('r2_calibrator') if isinstance(metadata, dict) else None
    if (model is None or not isinstance(gate, dict) or gate.get('live_switch_ready') is not True
            or dist is None or dist.whole_value is not None or board.whole_total is not None
            or evidence.whole_total is not None or any(f.scope == 'all' and f.metric == 'total' for f in known_facts)
            or board.prediction is None or board.prediction <= 0
            or board.upper is None):
        return raw, False
    lower = max(estimate[0], board.low, board.bid_value or 0, evidence.bid_value() or 0, risk_floor)
    if lower > board.upper:
        return max(risk_estimate[1], risk_floor) if risk_estimate else raw, False
    try:
        features = extract_r2_features(dist, board, evidence.display_range, len(known_facts), risk_evidence)
        delta = float(model.predict(features))
        # 超出正常模型范围的残差不参与校准。
        if not np.isfinite(delta) or abs(delta) > 1.0:
            return raw, False
        positive_trust, negative_trust = residual_trust(dist)
        delta *= negative_trust if delta < 0 else positive_trust
        multiplier = min(1.30, max(0.75, 1.0 + delta))
        reporting_evidence = replace(evidence, board_prediction=round(board.prediction * multiplier))
        adjusted = reporting_evidence.estimate()
        if adjusted is None:
            return raw, False
        return min(board.upper, max(lower, adjusted[1])), True
    except Exception:
        logging.getLogger(__name__).warning('R2 估值显示校准失败，保留原始预测', exc_info=True)
        return raw, False
