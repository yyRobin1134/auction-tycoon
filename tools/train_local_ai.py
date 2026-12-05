"""离线本地小 AI 训练脚本（R1 藏品嵌入 + R2 盘面残差校准 + R3 对手比率微模型，导出静态 ONNX）。

训练端运行在含 PyTorch/ONNX/sklearn 的 Python 环境；导出的 .onnx 模型仅依赖 OneDragon 自带的 onnxruntime/numpy/cv2 运行。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import cv2
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.local_ai import FEATURE_NAMES, extract_board_features, preprocess_crop_tensor
from auction_tycoon.revealed_matcher import collect_reconciled_crops
from auction_tycoon.simulator import _parse_board, _parse_facts, load_recorded_matches
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution


class TinyItemEmbedderNet(nn.Module):
    """极轻深度可分离 CNN（~220K 参数），输出 64 维 L2 归一化藏品嵌入向量。"""

    def __init__(self, emb_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            nn.Conv2d(128, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(160, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x).flatten(1)
        return F.normalize(self.head(feat), p=2, dim=1)


class TinyTabularMLP(nn.Module):
    """两层 SiLU 微网络（<20 KB），用于 R2 残差校准与 R3 对手封顶比率预测。"""

    def __init__(self, in_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 16)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.out(h)


def _read_rgb_utf8(path: Path) -> np.ndarray | None:
    buf = np.frombuffer(path.read_bytes(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None


def _augment_crop(img: np.ndarray, rng: np.random.Generator, *, size: int = 64) -> np.ndarray:
    h, w = img.shape[:2]
    # 模拟结算缩放与盘面截取之间的分辨率差异、微移、明暗起伏和轻微模糊。
    down_scale = float(rng.uniform(0.68, 1.0))
    if rng.random() < 0.7:
        dw, dh = max(12, round(w * down_scale)), max(12, round(h * down_scale))
        small = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
        work = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        work = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
    if dx or dy:
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        work = cv2.warpAffine(work, mat, (size, size), borderMode=cv2.BORDER_REPLICATE)
    alpha = float(rng.uniform(0.86, 1.15))
    beta = float(rng.uniform(-14.0, 14.0))
    work = np.clip(work.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        work = cv2.GaussianBlur(work, (3, 3), 0.6)
    return work


def train_r1_embedder(data_dir: Path, out_dir: Path, epochs: int = 90) -> dict:
    entries = collect_reconciled_crops(data_dir)
    if len(entries) < 8:
        return {'status': 'skipped', 'reason': f'verified_crops={len(entries)} < 8'}

    rng = np.random.default_rng(202612)
    by_class: dict[tuple[str, str, int, int, int], list[np.ndarray]] = defaultdict(list)
    for path, grade, cat, w, h, price in entries:
        rgb = _read_rgb_utf8(path)
        if rgb is not None:
            by_class[(grade, cat, w, h, price)].append(rgb)

    class_keys = sorted(by_class.keys())
    raw_imgs = [imgs[0] for imgs in (by_class[k] for k in class_keys)]
    print(f'[R1] Verified classes={len(class_keys)}, crop images={len(entries)}')

    torch.manual_seed(42)
    model = TinyItemEmbedderNet(emb_dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    temp = 0.09
    t0 = perf_counter()
    model.train()
    for ep in range(epochs):
        va_list, vb_list = [], []
        for k in class_keys:
            imgs = by_class[k]
            img_a = imgs[int(rng.integers(0, len(imgs)))]
            img_b = imgs[int(rng.integers(0, len(imgs)))]
            va_list.append(_augment_crop(img_a, rng))
            vb_list.append(_augment_crop(img_b, rng))
        xa = torch.from_numpy(preprocess_crop_tensor(va_list))
        xb = torch.from_numpy(preprocess_crop_tensor(vb_list))
        za = model(xa)
        zb = model(xb)
        logits = (za @ zb.T) / temp
        targets = torch.arange(len(class_keys), dtype=torch.long)
        loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    train_s = round(perf_counter() - t0, 2)

    model.eval()
    # 用未见强增强视图验证检索准确率
    holdout_ok = 0
    holdout_tot = 0
    with torch.no_grad():
        proto_vecs = []
        for k in class_keys:
            views = [cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA) for img in by_class[k]]
            vecs = model(torch.from_numpy(preprocess_crop_tensor(views))).numpy()
            proto = vecs.mean(axis=0)
            proto /= max(1e-6, float(np.linalg.norm(proto)))
            proto_vecs.append(proto.astype(np.float32))
        proto_mat = np.stack(proto_vecs, axis=0)
        for idx, k in enumerate(class_keys):
            q_views = [_augment_crop(by_class[k][0], rng) for _ in range(3)]
            q_vecs = model(torch.from_numpy(preprocess_crop_tensor(q_views))).numpy()
            same_bucket = [j for j, ck in enumerate(class_keys) if (ck[0], ck[2], ck[3]) == (k[0], k[2], k[3])]
            for q in q_vecs:
                if len(same_bucket) <= 1:
                    continue
                sims = [(proto_mat[j] @ q, j) for j in same_bucket]
                sims.sort(reverse=True)
                holdout_tot += 1
                if sims[0][1] == idx:
                    holdout_ok += 1

        # 测试实盘棋盘图 board_A_工业物资_2x1_480000 与结算库检索排名
        board_crop_test = None
        bc_path = data_dir / 'crops' / 'board_A_工业物资_2x1_480000' / '20261206_081842_r9c1.png'
        if bc_path.is_file():
            bc_rgb = _read_rgb_utf8(bc_path)
            if bc_rgb is not None:
                q_bc = model(torch.from_numpy(preprocess_crop_tensor([bc_rgb]))).numpy()[0]
                a21 = [(float(proto_mat[j] @ q_bc), class_keys[j]) for j, ck in enumerate(class_keys) if (ck[0], ck[2], ck[3]) == ('A', 2, 1)]
                a21.sort(reverse=True)
                board_crop_test = {
                    'top1': list(a21[0][1]) if a21 else None,
                    'top1_sim': round(a21[0][0], 4) if a21 else None,
                    'margin': round(a21[0][0] - a21[1][0], 4) if len(a21) > 1 else None,
                }

    emb_onnx = out_dir / 'item_embedder.onnx'
    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(emb_onnx),
        input_names=['image'], output_names=['embedding'],
        dynamic_axes={'image': {0: 'batch'}, 'embedding': {0: 'batch'}},
        opset_version=14,
    )
    emb_npz = out_dir / 'item_embeddings.npz'
    np.savez(
        emb_npz,
        embeddings=proto_mat,
        grades=np.array([k[0] for k in class_keys], dtype='U2'),
        categories=np.array([k[1] for k in class_keys], dtype='U16'),
        dimensions=np.array([(k[2], k[3], k[2] * k[3]) for k in class_keys], dtype=np.int32),
        prices=np.array([k[4] for k in class_keys], dtype=np.int64),
    )
    return {
        'status': 'trained',
        'classes': len(class_keys),
        'crops': len(entries),
        'train_seconds': train_s,
        'holdout_bucket_acc': round(holdout_ok / max(1, holdout_tot), 4),
        'holdout_pairs': holdout_tot,
        'board_crop_A_2x1_probe': board_crop_test,
        'model_kb': round(emb_onnx.stat().st_size / 1024, 1),
    }


def _build_tabular_datasets(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从全部历史完整对局（matches_corpus + 实盘 matches + frames_13）构造零泄漏分阶段训练集。"""
    catalog = load_catalog()
    matches_corpus = json.loads((ROOT / 'tests' / 'fixtures' / 'matches_corpus.json').read_text('utf-8'))

    rng = random.Random(202612)
    x_cal: list[np.ndarray] = []
    y_cal: list[float] = []
    p50_cal: list[float] = []
    act_cal: list[float] = []
    groups_cal: list[str] = []

    def _add_state(match_id: str, board: tuple[BoardItem, ...], facts: tuple[Fact, ...],
                   actual: int, disp: tuple[int, int] | None) -> None:
        if actual <= 0 or not board:
            return
        dist = simulate_board_scenarios(board, facts, catalog)
        if not dist.priced or dist.whole_value is not None:
            return
        bv = summarize_distribution(dist)
        if not bv.prediction or bv.prediction <= 0:
            return
        feat = extract_board_features(dist, bv, disp, len(facts))
        # 对齐未见格补估后的 p50 残差比例：actual / p50 - 1
        rel = max(-0.35, min(0.35, (actual - bv.prediction) / max(100_000.0, float(bv.prediction))))
        x_cal.append(feat)
        y_cal.append(rel)
        p50_cal.append(float(bv.prediction))
        act_cal.append(float(actual))
        groups_cal.append(match_id)

    # 1) 来自 matches_corpus.json 的 18 局完整结算布局，切分多阶段揭露盘面（30%..100%）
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
            _add_state(mid, tuple(partial), tuple(facts_list), actual, None)

    # 2) 来自实盘 matches/*.json 的最终结算对局与中间状态
    for mf in sorted((data_dir / 'matches').glob('*.json')):
        data = json.loads(mf.read_text('utf-8'))
        sett = data.get('settlement') or {}
        if not sett.get('reconciled') or not sett.get('blind_box_value'):
            continue
        actual = int(sett['blind_box_value'])
        snaps = data.get('final_snapshots') or []
        for snap in snaps[::max(1, len(snaps) // 3)]:
            b = _parse_board(snap.get('board', []))
            f = _parse_facts(snap.get('facts', []))
            disp = tuple(snap['display_range']) if snap.get('display_range') else None
            _add_state(f'live_{mf.stem}', b, f, actual, disp)

    return (
        np.stack(x_cal), np.asarray(y_cal, dtype=np.float32),
        np.asarray(p50_cal, dtype=np.float64), np.asarray(act_cal, dtype=np.float64),
        np.asarray(groups_cal, dtype=object),
        matches_corpus,
    )


def train_r2_calibrator(
    x: np.ndarray, y: np.ndarray, p50: np.ndarray, actual: np.ndarray, groups: np.ndarray, out_dir: Path,
) -> dict:
    """用严格按局分组的 GroupKFold 对比强正则 Ridge 与 TinyMLP，仅选取泛化更优的方案导出 ONNX。"""
    gkf = GroupKFold(n_splits=5)
    in_dim = x.shape[1]
    t0 = perf_counter()

    # 1) 强 L2 正则线性校准器（天然抗小样本过拟合）
    oof_ridge = np.zeros_like(y)
    alphas = np.logspace(0.5, 4.0, 20)
    for tr_idx, val_idx in gkf.split(x, y, groups):
        mu = x[tr_idx].mean(axis=0)
        sd = np.maximum(1e-3, x[tr_idx].std(axis=0))
        reg = RidgeCV(alphas=alphas).fit((x[tr_idx] - mu) / sd, y[tr_idx])
        oof_ridge[val_idx] = np.clip(reg.predict((x[val_idx] - mu) / sd), -0.22, 0.22)

    # 2) 保守正则化 TinyMLP
    def _fit_mlp(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[TinyTabularMLP, np.ndarray, np.ndarray]:
        mu = x_tr.mean(axis=0)
        sd = np.maximum(1e-3, x_tr.std(axis=0))
        xn = torch.from_numpy(((x_tr - mu) / sd).astype(np.float32))
        yt = torch.from_numpy(y_tr[:, None].astype(np.float32))
        torch.manual_seed(7)
        net = TinyTabularMLP(in_dim, hidden=12)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.15)
        for _ in range(120):
            pred = net(xn)
            loss = F.smooth_l1_loss(pred, yt, beta=0.08)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        return net, mu, sd

    oof_mlp = np.zeros_like(y)
    for tr_idx, val_idx in gkf.split(x, y, groups):
        net, mu, sd = _fit_mlp(x[tr_idx], y[tr_idx])
        with torch.no_grad():
            xv = torch.from_numpy(((x[val_idx] - mu) / sd).astype(np.float32))
            oof_mlp[val_idx] = np.clip(net(xv).numpy().reshape(-1), -0.22, 0.22)

    base_mape = float(np.mean(np.abs(p50 - actual) / actual))
    ridge_mape = float(np.mean(np.abs(p50 * (1.0 + oof_ridge) - actual) / actual))
    mlp_mape = float(np.mean(np.abs(p50 * (1.0 + oof_mlp) - actual) / actual))

    full_mu = x.mean(axis=0)
    full_sd = np.maximum(1e-3, x.std(axis=0))
    if ridge_mape <= mlp_mape:
        best_kind = 'ridge'
        best_mape = ridge_mape
        reg_full = RidgeCV(alphas=alphas).fit((x - full_mu) / full_sd, y)
        export_net = nn.Linear(in_dim, 1)
        with torch.no_grad():
            export_net.weight.copy_(torch.from_numpy(reg_full.coef_.astype(np.float32)[None, :]))
            export_net.bias.fill_(float(reg_full.intercept_))
        export_net.eval()
    else:
        best_kind = 'tiny_mlp'
        best_mape = mlp_mape
        export_net, full_mu, full_sd = _fit_mlp(x, y)

    cv_passed = best_mape < base_mape
    onnx_path = out_dir / 'residual_calibrator.onnx'
    torch.onnx.export(
        export_net, torch.randn(1, in_dim, dtype=torch.float32), str(onnx_path),
        input_names=['features'], output_names=['delta_ratio'],
        dynamic_axes={'features': {0: 'batch'}, 'delta_ratio': {0: 'batch'}},
        opset_version=14,
    )
    (out_dir / 'residual_calibrator_meta.json').write_text(json.dumps({
        'features': list(FEATURE_NAMES),
        'model_kind': best_kind,
        'cv_passed': cv_passed,
        'mean': full_mu.tolist(),
        'std': full_sd.tolist(),
        'oof_base_mape': round(base_mape, 4),
        'oof_cal_mape': round(best_mape, 4),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return {
        'status': 'trained',
        'model_kind': best_kind,
        'cv_passed': cv_passed,
        'snapshots': int(len(y)),
        'unique_matches': int(len(set(groups))),
        'oof_base_mape': round(base_mape, 4),
        'oof_ridge_mape': round(ridge_mape, 4),
        'oof_mlp_mape': round(mlp_mape, 4),
        'oof_cal_mape': round(best_mape, 4),
        'mape_delta': round(best_mape - base_mape, 4),
        'train_seconds': round(perf_counter() - t0, 2),
        'model_kb': round(onnx_path.stat().st_size / 1024, 1),
    }


def train_r3_rival_model(data_dir: Path, matches_corpus: list[dict], out_dir: Path) -> dict:
    rows_feat: list[list[float]] = []
    rows_ratio: list[float] = []
    # 从 18 局 matches_corpus + 实盘 settled 对局构建每局特征 -> 对手出价比例 P(B_rival | V)
    all_records = []
    for r in matches_corpus:
        all_records.append((
            float(r['blind_box_value']),
            float(r['winner_spend']),
            float(r.get('z_count', 0)),
            float(r.get('total_cells', 100)),
            float(len(r.get('items', []))),
            float(r.get('grade_counts', {}).get('S', 0)),
            0.0,
        ))
    for mf in sorted((data_dir / 'matches').glob('*.json')):
        d = json.loads(mf.read_text('utf-8'))
        sett = d.get('settlement') or {}
        if sett.get('blind_box_value') and sett.get('winner_spend'):
            gc = sett.get('grade_counts') or {}
            riv = d.get('rival_summary') or {}
            all_records.append((
                float(sett['blind_box_value']),
                float(d.get('rival_max_bid') or sett['winner_spend']),
                float(gc.get('Z', 0)),
                float(sett.get('total_cells') or 100),
                float(sum(gc.values()) or 30),
                float(gc.get('S', 0)),
                1.0 if riv.get('early_final') else 0.0,
            ))

    for val, spend, zc, cells, items, sc, early in all_records:
        if val <= 0 or spend <= 0:
            continue
        rows_feat.append([
            float(np.log1p(val / 1_000_000.0)),
            zc,
            sc / max(1.0, items),
            cells / 120.0,
            early,
        ])
        rows_ratio.append(max(0.55, min(1.05, spend / val)))

    x = np.asarray(rows_feat, dtype=np.float32)
    y = np.asarray(rows_ratio, dtype=np.float32)
    # 5 折 GroupKFold 校验对手出价比例模型的真实泛化误差
    gkf = GroupKFold(n_splits=5)
    dummy_groups = np.arange(len(y))
    oof_r = np.zeros_like(y)
    alphas = np.logspace(0.0, 3.5, 16)
    for tr_idx, val_idx in gkf.split(x, y, dummy_groups):
        mu_k = x[tr_idx].mean(axis=0)
        sd_k = np.maximum(1e-3, x[tr_idx].std(axis=0))
        reg_k = RidgeCV(alphas=alphas).fit((x[tr_idx] - mu_k) / sd_k, y[tr_idx])
        oof_r[val_idx] = np.clip(reg_k.predict((x[val_idx] - mu_k) / sd_k), 0.55, 1.05)
    oof_mae = float(np.mean(np.abs(oof_r - y)))
    baseline_mae = float(np.mean(np.abs(float(np.mean(y)) - y)))

    mu = x.mean(axis=0)
    sd = np.maximum(1e-3, x.std(axis=0))
    reg_full = RidgeCV(alphas=alphas).fit((x - mu) / sd, y)
    net = nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        net.weight.copy_(torch.from_numpy(reg_full.coef_.astype(np.float32)[None, :]))
        net.bias.fill_(float(reg_full.intercept_))
    net.eval()
    onnx_path = out_dir / 'rival_predictor.onnx'
    torch.onnx.export(
        net, torch.randn(1, x.shape[1], dtype=torch.float32), str(onnx_path),
        input_names=['rival_features'], output_names=['ratio'],
        dynamic_axes={'rival_features': {0: 'batch'}, 'ratio': {0: 'batch'}},
        opset_version=14,
    )
    (out_dir / 'rival_predictor_meta.json').write_text(json.dumps({
        'mean': mu.tolist(),
        'std': sd.tolist(),
        'samples': len(y),
        'oof_mae_ratio': round(oof_mae, 4),
        'baseline_mean_mae': round(baseline_mae, 4),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return {
        'status': 'trained',
        'samples': int(len(y)),
        'oof_mae_ratio': round(oof_mae, 4),
        'baseline_mean_mae': round(baseline_mae, 4),
        'model_kb': round(onnx_path.stat().st_size / 1024, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Train Auction Tycoon local micro-AI ONNX models.')
    parser.add_argument('--data-dir', default=r'../auto/plugin_data/auction_tycoon')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = data_dir / 'ml'
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = train_r1_embedder(data_dir, out_dir)
    x_cal, y_cal, p50_cal, act_cal, grp_cal, corpus = _build_tabular_datasets(data_dir)
    r2 = train_r2_calibrator(x_cal, y_cal, p50_cal, act_cal, grp_cal, out_dir)
    r3 = train_r3_rival_model(data_dir, corpus, out_dir)
    report = {'r1_embedder': r1, 'r2_calibrator': r2, 'r3_rival': r3}
    (out_dir / 'train_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
