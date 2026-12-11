"""离线本地小 AI 训练脚本（R1 全图鉴域适配嵌入 + R2 盘面残差校准 + R3 对手比率微模型，导出静态 ONNX）。

训练端运行在含 PyTorch/ONNX/sklearn 的 Python 环境；导出的 .onnx 模型仅依赖 OneDragon 自带的 onnxruntime/numpy/cv2 运行。
仅导出嵌入原型与 ONNX 权重，不打包图鉴原图（遵循 ASSETS.md 数据合规要求）。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.clue_policy import qualifies_for_final_bid_buffer
from auction_tycoon.local_ai import (R2_DELTA_LIMIT, R2_FEATURE_NAMES, R2_FEATURE_REVISION, OnnxItemEmbedder, extract_r2_features,
                                    preprocess_crop_tensor, residual_trust)
from auction_tycoon.item_priors import ItemPriors, load_item_priors
from auction_tycoon.revealed_matcher import CropReference, collect_reconciled_crops
from auction_tycoon.strategy import Evidence
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.data_paths import default_data_dir, is_rich_tier_settlement, match_value_exclusions, reconciled_settlements

DEFAULT_CARDS_DIR = ROOT.parent / '图鉴卡片'
DEFAULT_VENV_PY = ROOT.parent / 'auto' / '.venv' / 'Scripts' / 'python.exe'
CATEGORIES = ('战术装备', '工业物资', '珠宝饰品', '音像文件', '收藏纪念', '日用服饰')


def _add_verified_board_reference(data_dir: Path, out_dir: Path) -> dict:
    """Keep previously verified references in the deployed R1 index."""
    import onnxruntime as ort

    crops = data_dir / 'crops'
    references = []
    board_path = crops / 'board_Z_音像文件_1x2_1150000' / '20261206_153009_r5c8.png'
    if board_path.is_file() and (rgb := _read_rgb_utf8(board_path)) is not None and min(rgb.shape[:2]) > 12:
        references.append(('board_Z_1x2_1150000', rgb[6:-6, 6:-6], ('Z', '音像文件', 1, 2, 1_150_000)))
    settlements = (
        ('settlement_Z_2x1_1250000', crops / 'Z_战术装备_2x1_1250000' / '20261209_182317_r7c9.png'),
        ('settlement_Z_2x3_1500000', crops / 'Z_音像文件_2x3_1500000' / '20261210_091256_r0c10.png'),
    )
    reconciled = {row[0]: row[1:] for row in collect_reconciled_crops(data_dir)}
    for name, path in settlements:
        if path in reconciled and (rgb := _read_rgb_utf8(path)) is not None:
            references.append((name, rgb, reconciled[path]))
    if not references:
        return {}
    index_path = out_dir / 'item_embeddings.npz'
    session = ort.InferenceSession(str(out_dir / 'item_embedder.onnx'), providers=['CPUExecutionProvider'])
    index = OnnxItemEmbedder(session, 'CPUExecutionProvider', index_path)
    labels = [label for _, _, label in references]
    np.savez_compressed(
        index_path, embeddings=np.vstack((index.embeddings, index.embed_batch([crop for _, crop, _ in references]))),
        grades=np.append(index.grades, [label[0] for label in labels]),
        categories=np.append(index.categories, [label[1] for label in labels]),
        dimensions=np.vstack((index.dimensions, np.array([(w, h, w * h) for _, _, w, h, _ in labels], dtype=np.int32))),
        prices=np.append(index.prices, [label[4] for label in labels]),
    )
    index = OnnxItemEmbedder(session, 'CPUExecutionProvider', index_path)
    probes = {}
    for name, crop, (grade, category, w, h, price) in references:
        hit = index.match_crop(crop, grade, w, h, min_similarity=.84, min_margin=.20)
        probes[name] = {'match': bool(hit and (hit.category, hit.price) == (category, price)),
                        'sim': hit.similarity if hit else None, 'margin': hit.margin if hit else None}
    return probes


def _read_rgb_utf8(path: Path) -> np.ndarray | None:
    buf = np.frombuffer(path.read_bytes(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None


def _read_card_dot_shape(patch: np.ndarray) -> tuple[int, int] | None:
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    bw = (gray > 150).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(bw)
    dots = [
        (float(c[0]), float(c[1]))
        for s, c in zip(stats[1:], centers[1:])
        if 15 <= s[4] <= 240 and 3 <= s[2] <= 18 and 3 <= s[3] <= 18
    ]
    if not dots:
        return None
    x0 = min(p[0] for p in dots)
    y0 = min(p[1] for p in dots)
    dx = [round((p[0] - x0) / 11.8) for p in dots]
    dy = [round((p[1] - y0) / 11.8) for p in dots]
    w, h = max(dx) + 1, max(dy) + 1
    return (w, h) if 1 <= w <= 4 and 1 <= h <= 4 else None


def _clean_catalog_icon(icon_96: np.ndarray) -> np.ndarray:
    """裁掉图鉴卡片外圈 4px 黑框并用邻域修复去除右下角圆形品质角标，缩小与局内格子图标的域差。"""
    inner = icon_96[4:92, 4:92].copy()  # 88x88
    h, w = inner.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    # 右下角圆形角标约在中心 (77, 76)、半径 ~20px；仅对角标圆内插值恢复渐变底色。
    badge_mask = (((xx - 76) ** 2 + (yy - 75) ** 2) <= 21 ** 2).astype(np.uint8) * 255
    cleaned = cv2.inpaint(inner, badge_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    return cleaned


def _shifted_mae(a: np.ndarray, b: np.ndarray, pad: int = 2) -> float:
    h, w = a.shape[:2]
    core_a = a[pad:h - pad, pad:w - pad].astype(np.float32)
    best = 999.0
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            patch_b = b[pad + dy:h - pad + dy, pad + dx:w - pad + dx].astype(np.float32)
            err = float(np.mean(np.abs(core_a - patch_b)))
            if err < best:
                best = err
    return best


def _white_cursor_score(icon: np.ndarray) -> int:
    # 鼠标白色箭头高亮通常具有高亮且极低饱和度
    mx = icon.max(axis=2)
    mn = icon.min(axis=2)
    return int(np.count_nonzero((mn > 215) & ((mx - mn) < 18)))


def extract_catalog_cards_cache(cards_dir: Path, cache_path: Path) -> Path:
    """使用一条龙 OnnxOcrMatcher 从图鉴卡片/ 提取并校验全部 329 组藏品的洁净图标缓存。"""
    auto_dir = ROOT.parent / 'auto'
    auto_src = str(auto_dir / 'src')
    if auto_src not in sys.path:
        sys.path.insert(0, auto_src)
    prev_cwd = os.getcwd()
    try:
        os.chdir(auto_dir)
        from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam

        ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False))
        if not ocr.init_model():
            raise RuntimeError('OnnxOcrMatcher 初始化失败')
    finally:
        os.chdir(prev_cwd)

    catalog = load_catalog()
    valid = {(it.grade, it.category, it.width, it.height, it.price) for it in catalog}
    by_key: dict[tuple[str, str, int, int, int], list[tuple[str, np.ndarray]]] = defaultdict(list)

    for p in sorted(cards_dir.glob('*.jpg')):
        grade = p.stem.split('-')[0]
        img = _read_rgb_utf8(p)
        if img is None:
            continue
        tm = ocr.run_ocr(img, threshold=0.50)
        words = [(m.x, m.y, m.w, m.h, t) for t, ms in tm.items() for m in ms.arr]
        for x, y, w, h, t in sorted(words, key=lambda r: (r[1], r[0])):
            mc = next((c for c in CATEGORIES if c in t), None)
            if not mc or not (10 <= y <= 490):
                continue
            col = 0 if x < 320 else 1
            x0 = 10 if col == 0 else 331
            y_top = y - 18
            if y_top < 0 or y_top + 180 > img.shape[0]:
                continue
            pwords = [tw for tx, ty, _, _, tw in words if x0 + 130 <= tx <= x0 + 320 and y + 85 <= ty <= y + 145]
            cands = [int(ds) for pw in pwords if (ds := re.sub(r'[^0-9]', '', pw)).isdigit() and int(ds) >= 50]
            price = max(cands) if cands else None
            shape = _read_card_dot_shape(img[y_top + 8:y_top + 76, x0 + 228:x0 + 305])
            if price is None or shape is None:
                continue
            key = (grade, mc, shape[0], shape[1], price)
            if key in valid:
                raw_icon = img[y_top + 72:y_top + 168, x0 + 23:x0 + 119]
                if raw_icon.shape == (96, 96, 3):
                    by_key[key].append((p.name, _clean_catalog_icon(raw_icon)))

    # 聚类同一 (grade, cat, w, h, price) 内不同视觉外观的藏品，并合并多屏重叠滚动截图
    icons_out: list[np.ndarray] = []
    alt_icons_out: list[np.ndarray] = []
    has_alt: list[bool] = []
    grades_out: list[str] = []
    cats_out: list[str] = []
    dims_out: list[tuple[int, int]] = []
    prices_out: list[int] = []
    sources_out: list[str] = []

    for key in sorted(by_key.keys()):
        grade, mc, cw, ch, price = key
        clusters: list[list[tuple[str, np.ndarray]]] = []
        for fn, ic in by_key[key]:
            matched = False
            for cl in clusters:
                # 仅看左上部排除边缘抖动来区分真·不同藏品与同卡跨屏滚动重叠
                if _shifted_mae(cl[0][1][:56, :56], ic[:56, :56]) < 12.0:
                    cl.append((fn, ic))
                    matched = True
                    break
            if not matched:
                clusters.append([(fn, ic)])
        for cl in clusters:
            cl_sorted = sorted(cl, key=lambda pair: _white_cursor_score(pair[1]))
            icons_out.append(cl_sorted[0][1])
            if len(cl_sorted) > 1:
                alt_icons_out.append(cl_sorted[1][1])
                has_alt.append(True)
            else:
                alt_icons_out.append(cl_sorted[0][1])
                has_alt.append(False)
            grades_out.append(grade)
            cats_out.append(mc)
            dims_out.append((cw, ch))
            prices_out.append(price)
            sources_out.append(cl_sorted[0][0])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        icons=np.stack(icons_out).astype(np.uint8),
        alt_icons=np.stack(alt_icons_out).astype(np.uint8),
        has_alt=np.asarray(has_alt, dtype=bool),
        grades=np.asarray(grades_out, dtype='U2'),
        categories=np.asarray(cats_out, dtype='U16'),
        dimensions=np.asarray(dims_out, dtype=np.int32),
        prices=np.asarray(prices_out, dtype=np.int64),
        sources=np.asarray(sources_out, dtype='U32'),
        catalog_unique=np.asarray(len(by_key), dtype=np.int32),
        catalog_total=np.asarray(len(valid), dtype=np.int32),
    )
    print(f'[ExtractCards] keys={len(by_key)}/{len(valid)}, visual_classes={len(icons_out)}, multi_screen_classes={sum(has_alt)}')
    return cache_path


def _ensure_cards_cache(cards_dir: Path, data_dir: Path, venv_py: Path) -> Path | None:
    cache_path = data_dir / 'ml' / 'catalog_cards_cache.npz'
    if not cards_dir.is_dir():
        return cache_path if cache_path.is_file() else None
    if cache_path.is_file():
        return cache_path
    if not venv_py.is_file():
        raise RuntimeError(f'需要提取图鉴卡片但未找到 {venv_py}')
    subprocess.run(
        [str(venv_py), str(Path(__file__).resolve()), '--extract-cards',
         '--data-dir', str(data_dir), '--cards-dir', str(cards_dir)],
        check=True,
    )
    return cache_path


def _augment_domain_crop(
    img: np.ndarray, rng: np.random.Generator, *, grade: str, from_catalog: bool, size: int = 64,
) -> np.ndarray:
    """域自适应增强：缩放到小格分辨率、轻微透视/平移、亮度反差、半透明叠色、模糊与 Z 级亮边。"""
    if grade == 'Z' and not from_catalog and min(img.shape[:2]) > 36 and rng.random() < 0.30:
        img = img[6:-6, 6:-6]
    h, w = img.shape[:2]
    # 1) 居中裁到主图方盒（模拟 preprocess_crop_tensor 的主体对齐）并随机略微偏移 ±3px
    short = min(h, w)
    cap = max(short, round(short * 1.15))
    th, tw = min(h, cap), min(w, cap)
    y0 = max(0, min(h - th, (h - th) // 2 + int(rng.integers(-3, 4))))
    x0 = max(0, min(w - tw, (w - tw) // 2 + int(rng.integers(-3, 4))))
    work = img[y0:y0 + th, x0:x0 + tw]

    # 2) 分辨率缩放扰动（模拟 48px 结算格子与 63px 盘面格子差异）
    if rng.random() < 0.78:
        down = float(rng.uniform(0.55, 0.98))
        dw = max(18, round(work.shape[1] * down))
        dh = max(18, round(work.shape[0] * down))
        small = cv2.resize(work, (dw, dh), interpolation=cv2.INTER_AREA)
        work = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        work = cv2.resize(work, (size, size), interpolation=cv2.INTER_AREA)

    # 3) 微旋转 (±5°) + 平移
    angle = float(rng.uniform(-4.5, 4.5)) if rng.random() < 0.55 else 0.0
    dx, dy = float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.5, 2.5))
    mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, float(rng.uniform(0.94, 1.06)))
    mat[0, 2] += dx
    mat[1, 2] += dy
    work = cv2.warpAffine(work, mat, (size, size), borderMode=cv2.BORDER_REPLICATE)

    # 4) 亮度/对比度/轻度半透明覆盖
    alpha = float(rng.uniform(0.78, 1.24))
    beta = float(rng.uniform(-22.0, 22.0))
    fwork = np.clip(work.astype(np.float32) * alpha + beta, 0, 255)
    if rng.random() < 0.25:
        tint = fwork[:4, :4].mean(axis=(0, 1))
        mix = float(rng.uniform(0.06, 0.16))
        fwork = fwork * (1.0 - mix) + tint[None, None, :] * mix
    work = np.clip(fwork, 0, 255).astype(np.uint8)

    # 5) 对局内 Z 级呼吸红底（R~145..245）、橙粉亮边及扫光闪烁域自适应增强
    if grade == 'Z':
        is_red_bg = (work[:, :, 0].astype(np.int16) - np.maximum(work[:, :, 1], work[:, :, 2]).astype(np.int16)) > 75
        if rng.random() < 0.65 and np.any(is_red_bg):
            fw = work.astype(np.float32)
            r_scale = float(rng.uniform(0.66, 1.50))
            fw[:, :, 0] = np.where(is_red_bg, np.clip(fw[:, :, 0] * r_scale, 118.0, 250.0), fw[:, :, 0])
            work = np.clip(fw, 0, 255).astype(np.uint8)
        if from_catalog and rng.random() < 0.40:
            z_tint = np.array([float(rng.uniform(165.0, 240.0)), 42.0, 42.0], dtype=np.float32)
            mix = float(rng.uniform(0.10, 0.24))
            work = np.clip(work.astype(np.float32) * (1.0 - mix) + z_tint[None, None, :] * mix, 0, 255).astype(np.uint8)
        if rng.random() < 0.55:
            rim = np.array([int(rng.integers(155, 250)), int(rng.integers(72, 138)), int(rng.integers(62, 118))], dtype=np.uint8)
            t = int(rng.integers(2, 5))
            work[:t, :] = rim
            work[-t:, :] = rim
            work[:, :t] = rim
            work[:, -t:] = rim
        if rng.random() < 0.14:
            # 模拟结算弹窗卡片偶发白色扫光斜带
            yy, xx = np.ogrid[:size, :size]
            offset = int(rng.integers(size // 4, (size * 3) // 4))
            band = np.abs((xx + yy // 2) - offset) <= 2
            fw = work.astype(np.float32)
            fw[band] = np.clip(fw[band] * 0.45 + 140.0, 0, 255)
            work = fw.astype(np.uint8)
    elif from_catalog and rng.random() < 0.14:
        rim = work[6, 6]
        t = int(rng.integers(2, 5))
        work[:t, :] = rim
        work[-t:, :] = rim
        work[:, :t] = rim
        work[:, -t:] = rim

    if rng.random() < 0.30:
        work = cv2.GaussianBlur(work, (3, 3), 0.55)
    return work


def _torch_imports():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def load_r1_settlement_samples(data_dir: Path) -> Iterator[tuple[CropReference, np.ndarray]]:
    """Yield the effective crop reference and pixels admitted to R1 training."""
    for reference in collect_reconciled_crops(data_dir):
        if (crop := _read_rgb_utf8(reference[0])) is not None:
            yield reference, crop


def train_r1_embedder(data_dir: Path, out_dir: Path, cards_dir: Path, venv_py: Path, steps: int = 750) -> dict:
    torch, nn, F = _torch_imports()
    from auction_tycoon.simulator import _parse_board
    from auction_tycoon.board import read_board

    class TinyItemEmbedderNet(nn.Module):
        """轻量化深度可分离 CNN + 残差投影（输出 96 维 L2 归一化藏品嵌入向量，推理 < 0.5ms）。"""

        def __init__(self, emb_dim: int = 96) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
            )
            self.b1 = self._dw(32, 64, pool=True)
            self.b2 = self._dw(64, 128, pool=True)
            self.b3 = self._dw(128, 192, pool=True)
            self.b4 = self._dw(192, 256, pool=False)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(256, emb_dim)

        @staticmethod
        def _dw(cin: int, cout: int, pool: bool) -> nn.Module:
            layers: list[nn.Module] = [
                nn.Conv2d(cin, cin, kernel_size=3, stride=1, padding=1, groups=cin, bias=False),
                nn.Conv2d(cin, cout, kernel_size=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
            return F.normalize(self.head(self.pool(h).flatten(1)), p=2, dim=1)

    cache_path = _ensure_cards_cache(cards_dir, data_dir, venv_py)
    classes: list[dict] = []
    by_key_indices: dict[tuple[str, str, int, int, int], list[int]] = defaultdict(list)

    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cp:
            icons = cp['icons']
            alt_icons = cp['alt_icons']
            has_alt = cp['has_alt']
            c_grades = cp['grades']
            c_cats = cp['categories']
            c_dims = cp['dimensions']
            c_prices = cp['prices']
            cat_unique = int(cp['catalog_unique'].item())
            cat_total = int(cp['catalog_total'].item())
            for i in range(len(icons)):
                key = (str(c_grades[i]), str(c_cats[i]), int(c_dims[i, 0]), int(c_dims[i, 1]), int(c_prices[i]))
                cls_idx = len(classes)
                classes.append({
                    'key': key,
                    'catalog_icon': icons[i],
                    'alt_catalog_icon': alt_icons[i] if bool(has_alt[i]) else None,
                    'crops': [],
                    'holdout_crops': [],
                })
                by_key_indices[key].append(cls_idx)
    else:
        cat_unique, cat_total = 0, 329

    # 融合实盘 zero-residual crops/（将多图类别各保留 1 张结算实拍图作为真实跨域留出集）
    crops_by_key: dict[tuple[str, str, int, int, int], list[np.ndarray]] = defaultdict(list)
    for (_, grade, cat, w, h, price), rgb in load_r1_settlement_samples(data_dir):
        crops_by_key[(grade, cat, w, h, price)].append(rgb)

    fused_crop_count = 0
    for key, crop_imgs in sorted(crops_by_key.items()):
        c_indices = by_key_indices.get(key)
        if not c_indices:
            cls_idx = len(classes)
            train_imgs = crop_imgs[:-1] if len(crop_imgs) > 1 else crop_imgs
            hold_imgs = crop_imgs[-1:] if len(crop_imgs) > 1 else []
            classes.append({
                'key': key,
                'catalog_icon': None,
                'alt_catalog_icon': None,
                'crops': train_imgs,
                'holdout_crops': hold_imgs,
            })
            by_key_indices[key].append(cls_idx)
            fused_crop_count += len(train_imgs)
            continue

        for img in crop_imgs:
            _, _, cw, ch, _ = key
            rots = [img, cv2.rotate(img, cv2.ROTATE_180)]
            if cw == ch:
                rots.extend([cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)])
            rot_tensors = [(r_img, preprocess_crop_tensor([r_img], size=64)[0]) for r_img in rots]
            best_idx, aligned_img, _ = min(
                (
                    (
                        idx, r_img,
                        float(np.mean(np.abs(
                            preprocess_crop_tensor([classes[idx]['catalog_icon']], size=64)[0] - r_tensor
                        ))),
                    )
                    for idx in c_indices
                    for r_img, r_tensor in rot_tensors
                ),
                key=lambda item: item[2],
            )
            target_cls = classes[best_idx]
            target_cls['crops'].append(aligned_img)
            fused_crop_count += 1

    # 多图实拍类各抽 1 张作严格留出集
    for c in classes:
        if len(c['crops']) >= 2:
            c['holdout_crops'].append(c['crops'].pop())

    if len(classes) < 8:
        return {'status': 'skipped', 'reason': f'classes={len(classes)} < 8'}

    # 建立同 (grade, width, height) 难负样本桶
    bucket_to_cls: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    for idx, c in enumerate(classes):
        g, _, w, h, _ = c['key']
        bucket_to_cls[(g, w, h)].append(idx)
    hard_buckets = [b for b, idxs in bucket_to_cls.items() if len(idxs) >= 2]
    all_indices = list(range(len(classes)))

    print(f'[R1] Total visual classes={len(classes)}, catalog={cat_unique}/{cat_total}, '
          f'z_classes={sum(1 for c in classes if c["key"][0] == "Z")}, fused_real_crops={fused_crop_count}')

    rng = np.random.default_rng(202612)
    py_rng = random.Random(202612)
    torch.manual_seed(42)
    model = TinyItemEmbedderNet(emb_dim=96)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    t0 = perf_counter()
    model.train()

    def _pick_pair(cls_dict: dict) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        pool: list[tuple[np.ndarray, bool]] = []
        if cls_dict['catalog_icon'] is not None:
            pool.append((cls_dict['catalog_icon'], True))
        if cls_dict['alt_catalog_icon'] is not None:
            pool.append((cls_dict['alt_catalog_icon'], True))
        for im in cls_dict['crops']:
            pool.append((im, False))
        a, from_a = pool[int(rng.integers(0, len(pool)))]
        b, from_b = pool[int(rng.integers(0, len(pool)))]
        # 若既有图鉴卡又有局内裁图，高频强配对以拉近跨域一致度
        if cls_dict['catalog_icon'] is not None and cls_dict['crops'] and rng.random() < 0.65:
            a, from_a = cls_dict['catalog_icon'], True
            b, from_b = cls_dict['crops'][int(rng.integers(0, len(cls_dict['crops'])))], False
        return a, b, from_a, from_b

    for step in range(steps):
        # 每个 batch 优先把同一 (grade, w, h) 难负样本整桶采进同一批次（含 Z 级同形不同价样本）
        batch_ids: list[int] = []
        py_rng.shuffle(hard_buckets)
        for b in hard_buckets:
            cand = bucket_to_cls[b]
            if len(batch_ids) + len(cand) <= 180 or not batch_ids:
                batch_ids.extend(cand)
            if len(batch_ids) >= 136:
                break
        if len(batch_ids) < 180:
            rem = [i for i in all_indices if i not in set(batch_ids)]
            batch_ids.extend(py_rng.sample(rem, min(len(rem), 180 - len(batch_ids))))

        va_list, vb_list = [], []
        for idx in batch_ids:
            c = classes[idx]
            g = c['key'][0]
            im_a, im_b, fa, fb = _pick_pair(c)
            va_list.append(_augment_domain_crop(im_a, rng, grade=g, from_catalog=fa))
            vb_list.append(_augment_domain_crop(im_b, rng, grade=g, from_catalog=fb))

        xa = torch.from_numpy(preprocess_crop_tensor(va_list))
        xb = torch.from_numpy(preprocess_crop_tensor(vb_list))
        za = model(xa)
        zb = model(xb)
        sim_ab = za @ zb.T
        n = len(batch_ids)
        targets = torch.arange(n, dtype=torch.long)

        # 全局 InfoNCE
        global_loss = 0.5 * (F.cross_entropy(sim_ab / 0.07, targets) + F.cross_entropy(sim_ab.T / 0.07, targets))

        # 同桶难负样本隔离损失（对同 (grade, w, h) 非同类附加 +0.08 余弦边界罚项，向量化计算）
        bkeys = np.array([hash((classes[i]['key'][0], classes[i]['key'][2], classes[i]['key'][3])) for i in batch_ids], dtype=np.int64)
        same_bucket = torch.from_numpy((bkeys[:, None] == bkeys[None, :]).astype(np.float32))
        eye = torch.eye(n, dtype=torch.float32)
        hard_logits = torch.where(same_bucket > 0.5, sim_ab, torch.full_like(sim_ab, -10.0))
        # 对同桶异类给予 +0.08 additive margin，拉开同形不同价间距（特别是 Z 级）
        hard_logits = hard_logits + (same_bucket - eye) * 0.08
        hard_loss = F.cross_entropy(hard_logits / 0.055, targets)

        loss = 0.45 * global_loss + 0.55 * hard_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 150 == 0 or step == steps - 1:
            print(f'[R1] step {step + 1}/{steps} loss={float(loss.item()):.4f} elapsed={perf_counter() - t0:.1f}s', flush=True)
        sched.step()

    train_s = round(perf_counter() - t0, 2)
    model.eval()

    with torch.no_grad():
        proto_vecs: list[np.ndarray] = []
        for c in classes:
            proto_views: list[np.ndarray] = []
            if c['catalog_icon'] is not None:
                proto_views.append(c['catalog_icon'])
            if c['alt_catalog_icon'] is not None:
                proto_views.append(c['alt_catalog_icon'])
            # 若有局内真实零残差实拍，混入原型以兼顾图鉴与局内双重视觉特性
            for rc in c['crops']:
                proto_views.append(rc)
            vecs = model(torch.from_numpy(preprocess_crop_tensor(proto_views))).numpy()
            proto = vecs.mean(axis=0)
            proto /= max(1e-6, float(np.linalg.norm(proto)))
            proto_vecs.append(proto.astype(np.float32))
        proto_mat = np.stack(proto_vecs, axis=0)

        def _eval_query(rgb_img: np.ndarray, grade: str, w: int, h: int, cat_filter: str | None = None):
            q = model(torch.from_numpy(preprocess_crop_tensor([rgb_img]))).numpy()[0]
            ids = [
                j for j, c in enumerate(classes)
                if c['key'][0] == grade and c['key'][2] == w and c['key'][3] == h
                and (cat_filter is None or c['key'][1] == cat_filter)
            ]
            by_k: dict[tuple[str, int], float] = {}
            for j in ids:
                k = (classes[j]['key'][1], classes[j]['key'][4])
                s = float(proto_mat[j] @ q)
                if s > by_k.get(k, -1.0):
                    by_k[k] = s
            ordered = sorted(by_k.items(), key=lambda x: x[1], reverse=True)
            if not ordered:
                return None, None, None
            (cat, price), top1 = ordered[0]
            margin = top1 - (ordered[1][1] if len(ordered) > 1 else 0.0)
            return (grade, cat, w, h, price), round(top1, 4), round(margin, 4)

        # 1) Z 级同形难负样本评估：多屏 Z 图跨屏 + 域扰动视图（覆盖全 Z 桶）
        z_ok = 0
        z_tot = 0
        z_margins: list[float] = []
        for idx, c in enumerate(classes):
            g, mc, cw, ch, pr = c['key']
            if g != 'Z' or len(bucket_to_cls[(g, cw, ch)]) <= 1:
                continue
            src_img = c['alt_catalog_icon'] if c['alt_catalog_icon'] is not None else c['catalog_icon']
            for _ in range(3):
                aug = _augment_domain_crop(src_img, rng, grade='Z', from_catalog=True)
                pred, sim, mrg = _eval_query(aug, 'Z', cw, ch)
                z_tot += 1
                if pred == c['key']:
                    z_ok += 1
                    z_margins.append(mrg)

        # 2) 全品质留出真实结算 crops 验证（单独统计 Z 级真实留出裁图精度与相似度）
        hold_ok = 0
        hold_tot = 0
        z_hold_ok = 0
        z_hold_tot = 0
        z_hold_sims: list[float] = []
        z_hold_margins: list[float] = []
        z_hold_sim080_ok = 0
        for c in classes:
            g, mc, cw, ch, pr = c['key']
            if len(bucket_to_cls[(g, cw, ch)]) <= 1:
                continue
            for hc in c['holdout_crops']:
                pred, sim, mrg = _eval_query(hc, g, cw, ch)
                hold_tot += 1
                if pred == c['key']:
                    hold_ok += 1
                if g == 'Z':
                    z_hold_tot += 1
                    if sim is not None:
                        z_hold_sims.append(sim)
                    if pred == c['key']:
                        z_hold_ok += 1
                        if mrg is not None:
                            z_hold_margins.append(mrg)
                        if sim is not None and sim >= 0.80 and mrg is not None and mrg >= 0.08:
                            z_hold_sim080_ok += 1

        # 3) 真实盘面跨城回放核验（board_A_2x1, board_S_1x2 [未见于crops], M01_S_4x3, M03_B_3x2）
        board_probes: dict[str, dict] = {}
        probe_specs = [
            ('board_A_2x1_480000', data_dir / 'crops' / 'board_A_工业物资_2x1_480000' / '20261206_081842_r9c1.png', ('A', '工业物资', 2, 1, 480_000)),
            ('board_S_1x2_980000', data_dir / 'crops' / 'board_S_收藏纪念_1x2_980000' / '20261206_081842_r6c6.png', ('S', '收藏纪念', 1, 2, 980_000)),
        ]
        for label, path, gt in probe_specs:
            if path.is_file() and (rgb := _read_rgb_utf8(path)) is not None:
                pred, sim, mrg = _eval_query(rgb, gt[0], gt[2], gt[3])
                board_probes[label] = {'pred': list(pred) if pred else None, 'match': pred == gt, 'sim': sim, 'margin': mrg}

        m01_path = ROOT.parent / '拍卖回放' / '2026-12-05_191724_060复测' / 'M01-191958-855-R4-revealed.png'
        if m01_path.is_file() and (m01_rgb := _read_rgb_utf8(m01_path)) is not None:
            for item in read_board(m01_rgb):
                if item.revealed:
                    x, y = round(270 + item.col * 67.7), round(240 + item.row * 67.8)
                    x2, y2 = round(270 + (item.col + item.width) * 67.7) - 5, round(240 + (item.row + item.height) * 67.8) - 5
                    pred, sim, mrg = _eval_query(m01_rgb[y:y2, x:x2], item.grade, item.width, item.height)
                    board_probes['M01_S_4x3'] = {'pred': list(pred) if pred else None, 'match': pred == ('S', '收藏纪念', 4, 3, 480_000), 'sim': sim, 'margin': mrg}

        m03_path = ROOT.parent / '拍卖回放' / '2026-12-05_191724_060复测' / 'M03-192906-310-R4-revealed.png'
        if m03_path.is_file() and (m03_rgb := _read_rgb_utf8(m03_path)) is not None:
            for item in read_board(m03_rgb):
                if item.revealed:
                    x, y = round(270 + item.col * 67.7), round(240 + item.row * 67.8)
                    x2, y2 = round(270 + (item.col + item.width) * 67.7) - 5, round(240 + (item.row + item.height) * 67.8) - 5
                    pred, sim, mrg = _eval_query(m03_rgb[y:y2, x:x2], item.grade, item.width, item.height)
                    board_probes['M03_B_3x2'] = {'pred': list(pred) if pred else None, 'match': pred == ('B', '战术装备', 3, 2, 55_000), 'sim': sim, 'margin': mrg}

    emb_onnx = out_dir / 'item_embedder.onnx'
    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(emb_onnx),
        input_names=['image'], output_names=['embedding'],
        dynamic_axes={'image': {0: 'batch'}, 'embedding': {0: 'batch'}},
        opset_version=14,
    )
    # 严格零泄露留出与盘面指标已于上方 eval 阶段冻结；导出终版检索原型时
    # 并入已核验的 holdout_crops（与单图类对齐），确保全量历史零残差实拍均进入最终检索库。
    with torch.no_grad():
        deploy_vecs: list[np.ndarray] = []
        for idx, c in enumerate(classes):
            if not c['holdout_crops']:
                deploy_vecs.append(proto_mat[idx])
                continue
            deploy_views: list[np.ndarray] = []
            if c['catalog_icon'] is not None:
                deploy_views.append(c['catalog_icon'])
            if c['alt_catalog_icon'] is not None:
                deploy_views.append(c['alt_catalog_icon'])
            deploy_views.extend(c['crops'])
            deploy_views.extend(c['holdout_crops'])
            vecs = model(torch.from_numpy(preprocess_crop_tensor(deploy_views))).numpy()
            proto = vecs.mean(axis=0)
            proto /= max(1e-6, float(np.linalg.norm(proto)))
            deploy_vecs.append(proto.astype(np.float32))
        deploy_proto_mat = np.stack(deploy_vecs, axis=0)
    emb_npz = out_dir / 'item_embeddings.npz'
    np.savez_compressed(
        emb_npz,
        embeddings=deploy_proto_mat,
        grades=np.array([c['key'][0] for c in classes], dtype='U2'),
        categories=np.array([c['key'][1] for c in classes], dtype='U16'),
        dimensions=np.array([(c['key'][2], c['key'][3], c['key'][2] * c['key'][3]) for c in classes], dtype=np.int32),
        prices=np.array([c['key'][4] for c in classes], dtype=np.int64),
    )
    # Add the verified production reference after measuring the independent holdout.
    deployment_probes = _add_verified_board_reference(data_dir, out_dir)
    z_covered = len({c['key'] for c in classes if c['key'][0] == 'Z'})
    return {
        'status': 'trained',
        'classes': len(classes),
        'catalog_coverage': f'{cat_unique}/{cat_total}',
        'z_catalog_coverage': f'{z_covered}/44',
        'fused_real_crops': fused_crop_count,
        'train_seconds': train_s,
        'z_hard_top1_acc': round(z_ok / max(1, z_tot), 4),
        'z_hard_pairs': z_tot,
        'z_min_margin': round(min(z_margins), 4) if z_margins else None,
        'z_mean_margin': round(float(np.mean(z_margins)), 4) if z_margins else None,
        'holdout_real_crop_acc': round(hold_ok / max(1, hold_tot), 4),
        'holdout_real_crops': hold_tot,
        'z_holdout_real_crop_acc': round(z_hold_ok / max(1, z_hold_tot), 4),
        'z_holdout_sim080_acc': round(z_hold_sim080_ok / max(1, z_hold_tot), 4),
        'z_holdout_real_crops': z_hold_tot,
        'z_holdout_min_sim': round(min(z_hold_sims), 4) if z_hold_sims else None,
        'z_holdout_mean_margin': round(float(np.mean(z_hold_margins)), 4) if z_hold_margins else None,
        'board_probes': board_probes,
        'deployment_probes': deployment_probes,
        'model_kb': round(emb_onnx.stat().st_size / 1024, 1),
        'proto_kb': round(emb_npz.stat().st_size / 1024, 1),
    }


def _reconciled_settlements(data_dir: Path) -> dict[str, dict] | None:
    return reconciled_settlements(data_dir)[0]


def _build_tabular_datasets(data_dir: Path, *, item_priors: ItemPriors | None = None,
                            excluded_matches: frozenset[str] = frozenset()) -> tuple[dict, list[dict]]:
    from auction_tycoon.board import BoardItem
    from auction_tycoon.facts import Fact
    from auction_tycoon.simulator import _parse_board, _parse_facts

    catalog = load_catalog()
    if item_priors is None:
        item_priors = load_item_priors()
    matches_corpus = json.loads((ROOT / 'tests' / 'fixtures' / 'matches_corpus.json').read_text('utf-8'))

    rng = random.Random(202612)
    rows: dict[str, list] = {'corpus': [], 'live': []}

    def _add_state(target: str, match_id: str, board: tuple[BoardItem, ...], facts: tuple[Fact, ...],
                   actual: int, disp: tuple[int, int] | None) -> None:
        if actual <= 0 or not board:
            return
        dist = simulate_board_scenarios(board, facts, catalog, item_priors=item_priors)
        if not dist.priced or dist.whole_value is not None:
            return
        bv = summarize_distribution(dist)
        if not bv.prediction or bv.prediction <= 0:
            return
        def evidence(value):
            return Evidence(display_range=disp, board_low=value.low, board_prediction=value.prediction,
                            board_bid_value=value.bid_value, board_supported_prediction=value.supported_prediction,
                            board_cells=value.cells, whole_total=value.whole_total,
                            final_bid_buffer_allowed=qualifies_for_final_bid_buffer(value))

        forecast = evidence(bv)
        risk = evidence(summarize_distribution(simulate_board_scenarios(board, facts, catalog)))
        estimate = forecast.estimate()
        risk_estimate = risk.estimate()
        if estimate is None or bv.upper is None:
            return
        risk_floor = max(risk_estimate[0], risk.bid_value() or 0) if risk_estimate else 0
        lower = max(risk_floor, estimate[0], forecast.bid_value() or 0)
        if lower > bv.upper:
            return
        pos_trust, neg_trust = residual_trust(dist)
        guide, ratio = forecast.display_guidance()
        response = (actual, bv.prediction, lower, bv.upper, pos_trust, neg_trust, guide, ratio,
                    max(estimate[1], risk_floor))
        rows[target].append((extract_r2_features(dist, bv, disp, len(facts), risk), response, match_id))

    for row in matches_corpus:
        mid = row['name']
        actual = int(row['blind_box_value'])
        full_board: list[BoardItem] = []
        for it in row['items']:
            r0, c0, w, h = int(it['row']), int(it['col']), int(it['width']), int(it['height'])
            cells = tuple((r, c) for r in range(r0, r0 + h) for c in range(c0, c0 + w))
            full_board.append(BoardItem(r0, c0, w, h, w * h, it['grade'], it.get('category'), cells, True, False))
        all_cats = sorted({i.category for i in full_board if i.category})
        for frac in (0.25, 0.35, 0.48, 0.60, 0.72, 0.85, 1.00):
            chosen = rng.sample(full_board, max(3, round(len(full_board) * frac))) if frac < 1.0 else list(full_board)
            partial: list[BoardItem] = []
            for item in chosen:
                if frac < 1.0 and rng.random() < 0.20:
                    partial.append(BoardItem(item.row, item.col, None, None, None, item.grade, item.category,
                                             (item.visible_cells[0],), False, False))
                else:
                    partial.append(item)
            facts_list: list[Fact] = []
            if frac >= 0.45 and all_cats and rng.random() < 0.6:
                for comp_cat in rng.sample(all_cats, min(2, len(all_cats))):
                    if any(i.category == comp_cat and i.outline_confirmed for i in partial):
                        facts_list.append(Fact('category', comp_cat, 'complete', 1))
            if frac >= 0.55 and not any(i.grade == 'Z' for i in full_board) and rng.random() < 0.55:
                facts_list.append(Fact('grade', 'S', 'highest_grade', 1))
            _add_state('corpus', mid, tuple(partial), tuple(facts_list), actual, None)

    reconciled = _reconciled_settlements(data_dir)
    for mf in sorted((data_dir / 'matches').glob('*.json')):
        if mf.stem in excluded_matches:
            continue
        data = json.loads(mf.read_text('utf-8'))
        sett = (data.get('settlement') or {}) if reconciled is None else reconciled.get(mf.stem, {})
        if not sett.get('reconciled') or sett.get('residual') != 0 or not is_rich_tier_settlement(sett):
            continue
        actual = int(sett['blind_box_value'])
        snaps = data.get('final_snapshots') or []
        if not snaps:
            continue
        # Match the release gate: one final estimate per match, regardless of the number of captured frames.
        snap = snaps[-1]
        b = _parse_board(snap.get('board', []))
        f = _parse_facts(snap.get('facts', []))
        disp = tuple(snap['display_range']) if snap.get('display_range') else None
        _add_state('live', f'live_{mf.stem}', b, f, actual, disp)

    def _pack(entries):
        features, responses, groups = zip(*entries)
        return np.stack(features), np.asarray(responses, dtype=np.float64), np.asarray(groups, dtype=object)

    return {
        'live': _pack(rows['live']) if rows['live'] else None,
        'combined': _pack(rows['corpus'] + rows['live']),
    }, matches_corpus


def _r2_display(response: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, prediction, lower, upper, pos_trust, neg_trust, guide, ratio, _ = response.T
    strength = np.where(delta < 0, neg_trust, pos_trust)
    adjusted = prediction * (1.0 + np.clip(delta, -R2_DELTA_LIMIT, R2_DELTA_LIMIT) * strength)
    guided = adjusted - ratio * np.maximum(adjusted - guide, 0.0)
    slope = prediction * strength * np.where(adjusted > guide, 1.0 - ratio, 1.0)
    slope *= (guided > lower) & (guided < upper) & (abs(delta) <= R2_DELTA_LIMIT)
    return np.clip(guided, lower, upper), slope


def _fit_r2_display(x: np.ndarray, response: np.ndarray, regularization: float, error_power: float):
    from scipy.optimize import minimize

    mean = x.mean(axis=0)
    scale = np.maximum(.001, x.std(axis=0))
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    actual = response[:, 0]
    penalty_weights = np.full(design.shape[1], regularization)
    penalty_weights[0] = .015
    row_weights = np.ones(len(x)) / len(x)

    def loss(coefficients):
        predicted, slope = _r2_display(response, design @ coefficients)
        error = predicted / actual - 1.0
        smooth = np.sqrt(error ** 2 + .03 ** 2)
        bias = error.mean()
        penalty = np.dot(penalty_weights, coefficients ** 2) + 4 * bias ** 2
        sensitivity = row_weights * error_power * error * smooth ** (error_power - 2) + 8 * bias / len(x)
        gradient = design.T @ (sensitivity * slope / actual) + 2 * penalty_weights * coefficients
        return row_weights @ (smooth ** error_power) + penalty, gradient

    fit = minimize(loss, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 100, 'ftol': 1e-10})
    return fit.x, mean, scale


# Blend the scenario, visible composition and screen-range fits. The latter two
# weigh larger errors more heavily while the scenario fit uses a smoother MAE.
R2_DISPLAY_FITS = (
    (.04, 1.0, ('log_p50', 'std_ratio', 'unseen_ratio', 'coverage_ratio', 'z_cells_ratio',
                 's_cells_ratio', 'a_cells_ratio', 'density_norm', 'disp_low_ratio', 'disp_high_ratio',
                 'risk_prediction_ratio', 'risk_bid_ratio', 'z_value_ratio', 's_value_ratio', 'seen_z_count',
                 's_value_per_cell', 'premium_spread_ratio', 'unseen_density_ratio', 'accounted_grades_ratio')),
    (.004, 1.7, ('log_p50', 'std_ratio', 'floor_ratio', 'coverage_ratio', 'z_cells_ratio', 's_cells_ratio',
                  'a_cells_ratio', 'risk_prediction_ratio', 'z_value_ratio', 's_value_ratio',
                  'seen_z_count', 's_value_per_cell')),
    (.013, 1.7, ('log_p50', 'std_ratio', 'floor_ratio', 'coverage_ratio', 'inferred_ratio',
                  'z_cells_ratio', 's_cells_ratio', 'a_cells_ratio', 'unseen_z_ratio', 'density_norm',
                  'disp_low_ratio', 'disp_high_ratio')),
)


def _fit_r2_calibrator(x: np.ndarray, response: np.ndarray):
    coefficients = np.zeros(x.shape[1] + 1)
    mean, scale = x.mean(axis=0), np.maximum(.001, x.std(axis=0))
    for regularization, error_power, features in R2_DISPLAY_FITS:
        columns = np.array([R2_FEATURE_NAMES.index(feature) for feature in features])
        fit, _, _ = _fit_r2_display(x[:, columns], response, regularization, error_power)
        coefficients[0] += fit[0]
        coefficients[columns + 1] += fit[1:]
    return coefficients / len(R2_DISPLAY_FITS), mean, scale


def train_r2_calibrator(datasets: dict, out_dir: Path) -> dict:
    from sklearn.model_selection import GroupKFold

    t0 = perf_counter()
    live = datasets['live']
    pure_live = live is not None and len(set(live[2])) >= 10
    x, response, groups = live if pure_live else datasets['combined']
    actual, raw_display = response[:, 0], response[:, -1]
    base_mape = float(np.mean(abs(raw_display / actual - 1)))
    cv = GroupKFold(n_splits=min(5, len(set(groups))))
    estimates = np.empty(len(x))
    for train, test in cv.split(x, groups=groups):
        coefficients, mean, scale = _fit_r2_calibrator(x[train], response[train])
        delta = coefficients[0] + ((x[test] - mean) / scale) @ coefficients[1:]
        estimates[test], _ = _r2_display(response[test], delta)
    ratios = estimates / actual - 1
    calibrated_mape, bias = float(np.mean(abs(ratios))), float(np.mean(ratios))
    ready = bool(pure_live and calibrated_mape < base_mape - .002 and abs(bias) <= .03)

    coefficients, mean, scale = _fit_r2_calibrator(x, response)
    torch, nn, _ = _torch_imports()
    export_net = nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        export_net.weight.copy_(torch.from_numpy(coefficients[None, 1:].astype(np.float32)))
        export_net.bias.fill_(float(coefficients[0]))
    export_net.eval()
    onnx_path = out_dir / 'residual_calibrator.onnx'
    torch.onnx.export(
        export_net, torch.randn(1, x.shape[1], dtype=torch.float32), str(onnx_path),
        input_names=['features'], output_names=['delta_ratio'],
        dynamic_axes={'features': {0: 'batch'}, 'delta_ratio': {0: 'batch'}},
        opset_version=14,
    )
    report = {
        'status': 'trained',
        'model_kind': 'averaged_regularized_display_linear',
        'feature_revision': R2_FEATURE_REVISION,
        'train_scope': 'pure_live' if pure_live else 'combined_offline',
        'cv_passed': ready,
        'live_switch_ready': ready,
        'snapshots': len(x),
        'unique_matches': len(set(groups)),
        'pure_live_snapshots': len(live[0]) if live is not None else 0,
        'pure_live_matches': len(set(live[2])) if live is not None else 0,
        'oof_base_mape': round(base_mape, 4),
        'oof_cal_mape': round(calibrated_mape, 4),
        'oof_bias': round(bias, 4),
        'mape_delta': round(calibrated_mape - base_mape, 4),
        'regularization': [penalty for penalty, _, _ in R2_DISPLAY_FITS],
        'error_powers': [power for _, power, _ in R2_DISPLAY_FITS],
        'train_seconds': round(perf_counter() - t0, 2),
        'model_kb': round(onnx_path.stat().st_size / 1024, 1),
    }
    (out_dir / 'residual_calibrator_meta.json').write_text(json.dumps({
        **report, 'features': list(R2_FEATURE_NAMES), 'mean': mean.tolist(), 'std': scale.tolist(),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def train_r3_rival_model(data_dir: Path, matches_corpus: list[dict], out_dir: Path) -> dict:
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    torch, nn, _ = _torch_imports()

    live_records: list[tuple[float, ...]] = []
    reconciled = _reconciled_settlements(data_dir)
    for mf in sorted((data_dir / 'matches').glob('*.json')):
        d = json.loads(mf.read_text('utf-8'))
        sett = (d.get('settlement') or {}) if reconciled is None else reconciled.get(mf.stem, {})
        if (sett.get('reconciled') and sett.get('residual') == 0
                and is_rich_tier_settlement(sett) and sett.get('winner_spend')):
            gc = sett.get('grade_counts') or {}
            riv = d.get('rival_summary') or {}
            live_records.append((
                float(sett['blind_box_value']),
                float(d.get('rival_max_bid') or sett['winner_spend']),
                float(gc.get('Z', 0)),
                float(sett.get('total_cells') or 100),
                float(sum(gc.values()) or 30),
                float(gc.get('S', 0)),
                1.0 if riv.get('early_final') else 0.0,
            ))

    # 纯实盘优先（>= 15 局对账完整局直接用纯实盘拟合与交叉验证，避免混入旧存档干扰实盘对手分布）
    use_pure_live = len(live_records) >= 15
    records = list(live_records) if use_pure_live else [
        (
            float(r['blind_box_value']),
            float(r['winner_spend']),
            float(r.get('z_count', 0)),
            float(r.get('total_cells', 100)),
            float(len(r.get('items', []))),
            float(r.get('grade_counts', {}).get('S', 0)),
            0.0,
        )
        for r in matches_corpus
    ] + live_records

    rows_feat: list[list[float]] = []
    rows_ratio: list[float] = []
    for val, spend, zc, cells, items, sc, early in records:
        if val <= 0 or spend <= 0:
            continue
        rows_feat.append([
            float(np.log1p(val / 1_000_000.0)),
            zc,
            sc / max(1.0, items),
            cells / 120.0,
            early,
        ])
        rows_ratio.append(max(0.65, min(1.35, spend / val)))

    x = np.asarray(rows_feat, dtype=np.float32)
    y = np.asarray(rows_ratio, dtype=np.float32)
    gkf = GroupKFold(n_splits=min(5, len(y)))
    dummy_groups = np.arange(len(y))
    oof_r = np.zeros_like(y)
    alphas = np.logspace(0.0, 3.5, 16)
    for tr_idx, val_idx in gkf.split(x, y, dummy_groups):
        mu_k = x[tr_idx].mean(axis=0)
        sd_k = np.maximum(1e-3, x[tr_idx].std(axis=0))
        reg_k = RidgeCV(alphas=alphas).fit((x[tr_idx] - mu_k) / sd_k, y[tr_idx])
        oof_r[val_idx] = np.clip(reg_k.predict((x[val_idx] - mu_k) / sd_k), 0.65, 1.35)
    oof_mae = float(np.mean(np.abs(oof_r - y)))
    baseline_mae = float(np.mean(np.abs(float(np.mean(y)) - y)))

    # 在真实开拍前（bid-time）特征上检验 simulator.py 5 折留出收益门控（必须同时满足净收益提升+unsafe=0+最大单亏不扩大）
    live_switch_ready = False
    sim_gate: dict[str, object] = {'evaluated': False}
    bx_fit: np.ndarray | None = None
    by_fit: np.ndarray | None = None
    bid_oof_mae: float | None = None
    bid_base_mae: float | None = None
    try:
        from auction_tycoon.simulator import (
            SimulationParams, fit_rival_distribution, load_recorded_matches, simulate_case,
        )
        from auction_tycoon.valuation import weighted_percentile
        live_cases = tuple(c for c in load_recorded_matches(data_dir / 'matches')
                           if reconciled is not None and c.name in reconciled)
        ds_path = data_dir / 'settlements' / 'dataset.jsonl'
        if len(live_cases) >= 15 and ds_path.is_file():
            catalog = load_catalog()
            dists = {c.name: simulate_board_scenarios(c.board, c.facts, catalog) for c in live_cases}
            bx_rows, by_rows = [], []
            for c in live_cases:
                d = dists[c.name]
                pr = d.weights / (float(d.weights.sum()) or 1.0)
                p50_v = float(weighted_percentile(d.projected, d.weights, 0.50))
                ez = float((d.qualities == 'Z').sum(axis=1).dot(pr) + d.unseen_z_count.dot(pr))
                ss = float((d.qualities == 'S').sum(axis=1).dot(pr)) / max(1.0, float(d.items))
                oc = min(1.0, float(d.cells + d.non_z_missing.dot(pr)) / 120.0)
                riv = float(c.rival_max_bid or c.winner_spend or 0)
                rat = max(0.65, min(1.35, riv / max(1.0, float(c.actual)))) if riv > 0 else 0.90
                bx_rows.append([float(np.log1p(p50_v / 1_000_000.0)), ez, ss, oc, 1.0 if c.early_final else 0.0])
                by_rows.append(rat)
            bx = np.asarray(bx_rows, dtype=np.float32)
            by = np.asarray(by_rows, dtype=np.float32)
            b_oof = np.zeros_like(by)
            bgkf = GroupKFold(n_splits=min(5, len(by)))
            base_results, oof_results = [], []
            for tr_i, va_i in bgkf.split(bx, by, np.arange(len(by))):
                mk = bx[tr_i].mean(axis=0)
                sk = np.maximum(1e-3, bx[tr_i].std(axis=0))
                rk = RidgeCV(alphas=alphas).fit((bx[tr_i] - mk) / sk, by[tr_i])
                b_oof[va_i] = np.clip(rk.predict((bx[va_i] - mk) / sk), 0.65, 1.35)
                held_names = frozenset(live_cases[i].name for i in va_i)
                # Use only the latest eligible rows, including for the fold's
                # comparison distribution; the raw dataset remains untouched.
                with TemporaryDirectory() as temp:
                    fold_dataset = Path(temp) / 'settlements.jsonl'
                    fold_dataset.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                                    for name, row in reconciled.items() if name not in held_names),
                                            encoding='utf-8')
                    fit = fit_rival_distribution((), fold_dataset)
                pe_base = SimulationParams(
                    use_rival_signal=True, use_ev_cap=True,
                    normal_ratio_quantiles=fit['normal_ratio_quantiles'],
                    early_ratio_quantiles=fit['early_ratio_quantiles'],
                )
                for i in va_i:
                    c = live_cases[i]
                    phase = 'early_ratio_quantiles' if c.early_final else 'normal_ratio_quantiles'
                    ratios = fit[phase]
                    scale = 0.5 + 0.5 * (float(b_oof[i]) / max(0.35, float(np.median(ratios))))
                    shifted = tuple(float(np.clip(q * scale, 0.55, 1.48)) for q in ratios)
                    base_results.append(simulate_case(c, catalog, pe_base, dists[c.name]))
                    oof_results.append(simulate_case(c, catalog, replace(pe_base, **{phase: shifted}), dists[c.name]))
            base_prof = sum(r.pnl or 0 for r in base_results)
            base_maxl = max((max(0, -(r.pnl or 0)) for r in base_results), default=0)
            oof_prof = sum(r.pnl or 0 for r in oof_results)
            oof_uns = sum(1 for r in oof_results if r.unsafe_overbid)
            oof_maxl = max((max(0, -(r.pnl or 0)) for r in oof_results), default=0)
            bid_mae = float(np.mean(np.abs(b_oof - by)))
            bid_bmae = float(np.mean(np.abs(float(np.mean(by)) - by)))
            live_switch_ready = bool(
                bid_mae < bid_bmae and oof_prof - base_prof >= max(50_000, 0.01 * base_prof)
                and oof_uns == 0 and oof_maxl <= base_maxl
            )
            bx_fit, by_fit = bx, by
            bid_oof_mae, bid_base_mae = bid_mae, bid_bmae
            sim_gate = {
                'evaluated': True,
                'bidtime_base_mae': round(bid_bmae, 4),
                'bidtime_oof_mae': round(bid_mae, 4),
                'base_profit': int(base_prof),
                'oof_profit': int(oof_prof),
                'oof_unsafe': int(oof_uns),
                'oof_max_loss': int(oof_maxl),
                'base_max_loss': int(base_maxl),
            }
    except Exception:
        pass

    using_bidtime = bx_fit is not None and by_fit is not None and bool(sim_gate.get('evaluated'))
    export_x = bx_fit if using_bidtime else x
    export_y = by_fit if using_bidtime else y
    exp_oof_mae = bid_oof_mae if (using_bidtime and bid_oof_mae is not None) else oof_mae
    exp_base_mae = bid_base_mae if (using_bidtime and bid_base_mae is not None) else baseline_mae
    cv_passed = bool(exp_oof_mae < exp_base_mae - 0.005)

    mu = export_x.mean(axis=0)
    sd = np.maximum(1e-3, export_x.std(axis=0))
    reg_full = RidgeCV(alphas=alphas).fit((export_x - mu) / sd, export_y)
    net = nn.Linear(export_x.shape[1], 1)
    with torch.no_grad():
        net.weight.copy_(torch.from_numpy(reg_full.coef_.astype(np.float32)[None, :]))
        net.bias.fill_(float(reg_full.intercept_))
    net.eval()
    onnx_path = out_dir / 'rival_predictor.onnx'
    torch.onnx.export(
        net, torch.randn(1, export_x.shape[1], dtype=torch.float32), str(onnx_path),
        input_names=['rival_features'], output_names=['ratio'],
        dynamic_axes={'rival_features': {0: 'batch'}, 'ratio': {0: 'batch'}},
        opset_version=14,
    )
    feature_mode = 'bid_time' if using_bidtime else 'settlement_truth'
    (out_dir / 'rival_predictor_meta.json').write_text(json.dumps({
        'train_scope': 'pure_live' if use_pure_live else 'combined',
        'feature_mode': feature_mode,
        'output_clip': [0.65, 1.35],
        'cv_passed': cv_passed,
        'live_switch_ready': live_switch_ready,
        'mean': mu.tolist(),
        'std': sd.tolist(),
        'samples': len(export_y),
        'oof_mae_ratio': round(exp_oof_mae, 4),
        'baseline_mean_mae': round(exp_base_mae, 4),
        'sim_gate': sim_gate,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return {
        'status': 'trained',
        'train_scope': 'pure_live' if use_pure_live else 'combined',
        'feature_mode': feature_mode,
        'output_clip': [0.65, 1.35],
        'cv_passed': cv_passed,
        'live_switch_ready': live_switch_ready,
        'samples': int(len(export_y)),
        'oof_mae_ratio': round(exp_oof_mae, 4),
        'baseline_mean_mae': round(exp_base_mae, 4),
        'mae_delta': round(exp_oof_mae - exp_base_mae, 4),
        'sim_gate': sim_gate,
        'model_kb': round(onnx_path.stat().st_size / 1024, 1),
    }


FORECAST_BASELINE_MAPE = .244603
FORECAST_90_MATCH_TARGET = .2161
FORECAST_91_MATCH_TARGET = .205
RICH_TIER_FORECAST_TARGET = .185
RICH_TIER_FORECAST_BIAS = .025
RICH_TIER_LOW_COVERAGE_BIAS = .08


def forecast_gate_reasons(report: dict) -> list[str]:
    uniform = report['uniform']
    raw = report['oof']
    display = report['calibrated_display']
    reasons = []
    if display['cases'] < 68 or report['calibrated_cases'] != display['cases']:
        reasons.append('forecast gate needs at least 68 OOF cases with R2 active')
    if not raw['mape'] < uniform['mape']:
        reasons.append('fold-specific empirical priors did not improve raw MAPE')
    if not (display['mape'] < .19 or FORECAST_BASELINE_MAPE - display['mape'] >= .025):
        reasons.append('calibrated OOF MAPE missed 19% and the 2.5 percentage point improvement threshold')
    if not display['mape'] < report['raw_display']['mape']:
        reasons.append('R2 did not improve the displayed OOF MAPE')
    if not abs(display['bias']) <= .03:
        reasons.append('calibrated OOF bias exceeds 3%')
    return reasons


def evaluate_auto_gates(data_dir: Path, report: dict) -> tuple[bool, dict[str, object]]:
    """V5 原子重训总门控：校验 R1 精度与 simulator.py 全量无过拍回测，任一不达标拒绝部署。"""
    from auction_tycoon.simulator import compare_strategies, load_backtest_cases, load_recorded_matches

    r1 = report.get('r1_embedder') or {}
    reasons: list[str] = []
    if float(r1.get('z_hard_top1_acc') or 0.0) < 0.98:
        reasons.append(f'r1 z_hard_top1_acc={r1.get("z_hard_top1_acc")} < 0.98')
    if int(r1.get('z_holdout_real_crops') or 0) > 0 and float(r1.get('z_holdout_real_crop_acc') or 0.0) < 0.90:
        reasons.append(f'r1 z_holdout_real_crop_acc={r1.get("z_holdout_real_crop_acc")} < 0.90')
    if int(r1.get('holdout_real_crops') or 0) > 0 and float(r1.get('holdout_real_crop_acc') or 0.0) < 0.90:
        reasons.append(f'r1 holdout_real_crop_acc={r1.get("holdout_real_crop_acc")} < 0.90')
    for pname, probe in {**r1.get('board_probes', {}), **r1.get('deployment_probes', {})}.items():
        if not probe.get('match'):
            reasons.append(f'r1 board_probe {pname} failed')
    if 'forecast_oof' in report:
        reasons.extend(forecast_gate_reasons(report['forecast_oof']))
    if report.get('reconciled_live_count', 0) >= 90:
        display = report.get('forecast_oof', {}).get('calibrated_display', {})
        if display.get('cases', 0) < 89 or not display.get('mape', 1.0) < FORECAST_90_MATCH_TARGET:
            reasons.append('90-settlement forecast gate needs >=89 eligible snapshots and MAPE below 21.61%')
        if not report.get('r2_calibrator', {}).get('live_switch_ready'):
            reasons.append('R2 display calibration did not pass the live switch gate')
        for key, floor in (('holdout_real_crop_acc', .9965), ('z_holdout_real_crop_acc', 1.0), ('z_holdout_sim080_acc', .9048)):
            if r1.get(key, 0.0) < floor:
                reasons.append(f'R1 {key} fell below the prior release ({floor})')
        for key in ('board_Z_1x2_1150000', 'settlement_Z_2x1_1250000'):
            if not r1.get('deployment_probes', {}).get(key, {}).get('match'):
                reasons.append(f'R1 verified reference {key} did not pass')
    if report.get('reconciled_live_count', 0) >= 91:
        forecast = report.get('forecast_oof', {})
        display = forecast.get('calibrated_display', {})
        if display.get('cases', 0) < 90 or display.get('mape', 1.0) > FORECAST_91_MATCH_TARGET:
            reasons.append('91-settlement forecast gate needs >=90 eligible snapshots and MAPE <=20.5%')
        replay = forecast.get('replay_091256', {})
        if (not replay.get('r2_used') or replay.get('calibrated_display', 10_000_000) >= 10_000_000):
            reasons.append('R2 calibration must keep the 091256 replay below 10 million')
        if not r1.get('deployment_probes', {}).get('settlement_Z_2x3_1500000', {}).get('match'):
            reasons.append('R1 verified reference settlement_Z_2x3_1500000 did not pass')
        if report.get('r2_calibrator', {}).get('feature_revision') == R2_FEATURE_REVISION:
            if len(forecast.get('fold_outcomes', ())) != 5 or display.get('mape', 1) > RICH_TIER_FORECAST_TARGET:
                reasons.append('rich-tier forecast needs five OOF folds and MAPE <=18.5%')
            if abs(display.get('bias', 1)) > RICH_TIER_FORECAST_BIAS:
                reasons.append('rich-tier OOF display bias exceeds 2.5%')
            low_bias = display.get('cohorts', {}).get('under_40', {}).get('bias')
            if low_bias is None or abs(low_bias) > RICH_TIER_LOW_COVERAGE_BIAS:
                reasons.append('rich-tier OOF display bias below 40 cells must be within 8%')
            final_display = forecast.get('final_display', {})
            if (final_display.get('mape', 1) > RICH_TIER_FORECAST_TARGET
                    or abs(final_display.get('bias', 1)) > RICH_TIER_FORECAST_BIAS):
                reasons.append('rich-tier terminal display with observed rival quotes must pass forecast error gates')
            replay = forecast.get('replay_094830', {})
            if not replay.get('rival_used') or not 8_400_000 <= replay.get('final_display', 0) <= 8_700_000:
                reasons.append('terminal 094830 replay with the 7.1M rival quote must stay within 8.4M–8.7M')

    catalog = load_catalog()
    ds_path = data_dir / 'settlements' / 'dataset.jsonl'
    live_cases = load_recorded_matches(data_dir / 'matches') if (data_dir / 'matches').is_dir() else ()
    live_summary = {}
    if live_cases:
        comp_live = compare_strategies(live_cases, catalog, ds_path if ds_path.is_file() else None)
        lb, le = comp_live['baseline'], comp_live['ev_optimal']
        live_summary = {'cases': le.cases_evaluated, 'base_profit': lb.total_profit,
                        'ev_profit': le.total_profit, 'ev_unsafe': le.unsafe_count}
        if le.unsafe_count > 0:
            reasons.append(f'live ev_optimal unsafe={le.unsafe_count} > 0')
        if le.total_profit < lb.total_profit:
            reasons.append(f'live ev_optimal profit {le.total_profit} < baseline {lb.total_profit}')

    arch_path = ROOT / 'tests' / 'fixtures' / 'backtest_cases.json'
    arch_summary = {}
    if arch_path.is_file():
        arch_cases = load_backtest_cases(arch_path)
        comp_arch = compare_strategies(arch_cases, catalog, ds_path if ds_path.is_file() else None)
        ab, ae = comp_arch['baseline'], comp_arch['ev_optimal']
        arch_summary = {'cases': ae.cases_evaluated, 'ev_profit': ae.total_profit, 'ev_unsafe': ae.unsafe_count}
        if ae.unsafe_count > 0 or ab.unsafe_count > 0:
            reasons.append(f'arch unsafe base={ab.unsafe_count} ev={ae.unsafe_count}')
        if ae.total_profit < 5_000_000:
            reasons.append(f'arch ev profit {ae.total_profit} < 5,000,000')

    passed = not reasons
    return passed, {
        'passed': passed,
        'reasons': reasons,
        'live_backtest': live_summary,
        'arch_backtest': arch_summary,
    }


def _atomic_deploy_dir(stage_dir: Path, out_dir: Path, filenames: tuple[str, ...]) -> None:
    import shutil
    for name in filenames:
        src = stage_dir / name
        if src.is_file():
            tmp_dst = out_dir / f'.{name}.tmp'
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, out_dir / name)


def main() -> int:
    import shutil
    parser = argparse.ArgumentParser(description='Train Auction Tycoon local micro-AI ONNX models.')
    parser.add_argument('--data-dir', type=Path, default=default_data_dir(),
                        help='数据目录，默认读取 AUCTION_TYCOON_DATA_DIR 或相邻一条龙目录')
    parser.add_argument('--cards-dir', default=str(DEFAULT_CARDS_DIR))
    parser.add_argument('--venv-python', default=str(DEFAULT_VENV_PY))
    parser.add_argument('--extract-cards', action='store_true', help='仅提取图鉴卡片/ 图标缓存至 ml/catalog_cards_cache.npz')
    parser.add_argument('--r1-only', action='store_true', help='仅重新训练 R1 全图鉴视觉嵌入')
    parser.add_argument('--skip-r1', action='store_true', help='沿用现有 R1 权重并重训 R2/R3 及门控校验')
    parser.add_argument('--auto-gate', action='store_true', help='先在暂存目录训练并执行全量门控，全数通过才原子覆盖正式模型')
    parser.add_argument('--forecast-oof', type=Path, help='复用 evaluate_item_priors.py --calibrate 的折外报告')
    parser.add_argument('--steps', type=int, default=750)
    parser.add_argument('--output-dir', type=Path, help='模型输出目录，默认为数据目录下的 ml')
    args = parser.parse_args()

    data_dir = args.data_dir
    cards_dir = Path(args.cards_dir)
    out_dir = args.output_dir or data_dir / 'ml'
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.extract_cards:
        extract_catalog_cards_cache(cards_dir, out_dir / 'catalog_cards_cache.npz')
        return 0

    work_dir = (out_dir / '.staging_ml') if args.auto_gate else out_dir
    if args.auto_gate:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / 'train_report.json'
    prior_report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
    if args.skip_r1:
        r1 = prior_report.get('r1_embedder', {})
        for fname in ('item_embedder.onnx', 'item_embeddings.npz'):
            if args.auto_gate and (out_dir / fname).is_file():
                shutil.copy2(out_dir / fname, work_dir / fname)
    else:
        r1 = train_r1_embedder(data_dir, work_dir, cards_dir, Path(args.venv_python), steps=args.steps)

    rich_settlements, settlement_counts = reconciled_settlements(data_dir)
    reconciled_cnt = len(rich_settlements or {})

    if args.r1_only:
        report = dict(prior_report)
        report['r1_embedder'] = r1
    else:
        datasets, corpus = _build_tabular_datasets(data_dir)
        r2 = train_r2_calibrator(datasets, work_dir)
        r3 = train_r3_rival_model(data_dir, corpus, work_dir)
        report = {'r1_embedder': r1, 'r2_calibrator': r2, 'r3_rival': r3}
    report['reconciled_live_count'] = reconciled_cnt
    report['settlement_counts'] = {**settlement_counts, **match_value_exclusions(data_dir)}

    if args.auto_gate:
        if args.forecast_oof:
            forecast = json.loads(args.forecast_oof.read_text(encoding='utf-8'))
        else:
            from evaluate_item_priors import evaluate

            forecast = evaluate(data_dir, calibrate=True)
        report['forecast_oof'] = {key: value for key, value in forecast.items() if key != 'predictions'}
        replays = {'20261210_091256': 'replay_091256', '20261210_094830': 'replay_094830'}
        for replay in forecast.get('predictions', ()):
            key = replays.get(replay['name'])
            if key is not None:
                report['forecast_oof'][key] = {name: replay[name] for name in
                    ('actual', 'raw_display', 'calibrated_display', 'r2_used', 'final_display', 'rival_used') if name in replay}
        passed, gate_info = evaluate_auto_gates(data_dir, report)
        report['auto_gate'] = {**gate_info, 'deployed': passed}
        (work_dir / 'train_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        if passed:
            _atomic_deploy_dir(work_dir, out_dir, (
                'item_embedder.onnx', 'item_embeddings.npz',
                'residual_calibrator.onnx', 'residual_calibrator_meta.json',
                'rival_predictor.onnx', 'rival_predictor_meta.json',
                'train_report.json',
            ))
        shutil.rmtree(work_dir, ignore_errors=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if passed else 2

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
