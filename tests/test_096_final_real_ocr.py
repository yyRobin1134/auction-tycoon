import os
from pathlib import Path
import sys
from time import perf_counter
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.screen import FinalRoiAnchors, Text, read_final_fast_view, read_view
from auction_tycoon.strategy import Evidence


AUTO_DIR = ROOT.parent / 'auto'
OCR_MODELS_DIR = AUTO_DIR / 'assets' / 'models' / 'onnx_ocr'
FIXTURE_NPZ = ROOT / 'tests' / 'fixtures' / 'final_real_rois.npz'
REPLAY_DIR = ROOT.parent / '拍卖回放' / '2026-12-05_191724_060复测'


def _load_real_onnx_ocr():
    """在隔离 stub sys.modules 的条件下加载一条龙真实 OnnxOcrMatcher。"""
    if not OCR_MODELS_DIR.is_dir() or not (AUTO_DIR / 'src').is_dir():
        return None
    saved_modules = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == 'one_dragon' or k.startswith('one_dragon.')
    }
    auto_src = str(AUTO_DIR / 'src')
    added_src = auto_src not in sys.path
    if added_src:
        sys.path.insert(0, auto_src)
    prev_cwd = os.getcwd()
    try:
        os.chdir(AUTO_DIR)
        from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam

        ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False))
        if not ocr.init_model():
            return None
        return ocr
    finally:
        os.chdir(prev_cwd)
        for k in [k for k in list(sys.modules) if k == 'one_dragon' or k.startswith('one_dragon.')]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def _assemble_canvas_from_fixture(npz: np.lib.npyio.NpzFile, idx: int) -> np.ndarray:
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    slices = {
        'high': (268, 316, 1540, 1715),
        'timer': (38, 88, 926, 988),
        'draft': (672, 730, 1455, 1665),
        'rem': (885, 948, 1525, 1620),
        'btn_add': (769, 797, 1436, 1526),
        'btn_add_large': (768, 796, 1647, 1737),
        'btn_sub': (769, 797, 1225, 1315),
        'btn_confirm': (982, 1010, 1601, 1691),
        'badge_self': (154, 188, 86, 120),
        'badge_leader': (273, 307, 1738, 1772),
    }
    for key, (y1, y2, x1, x2) in slices.items():
        canvas[y1:y2, x1:x2] = npz[f'{idx}_{key}']
    return canvas


class Test096FinalRealOcr(unittest.TestCase):
    ocr = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.ocr = _load_real_onnx_ocr()
        if cls.ocr is None:
            raise unittest.SkipTest('未检测到本地 OneDragon onnx_ocr 模型资产')

    def test_real_roi_fixtures_with_real_onnx_ocr(self) -> None:
        self.assertTrue(FIXTURE_NPZ.is_file(), f'缺少真实终拍 ROI 夹具: {FIXTURE_NPZ}')
        anchors = FinalRoiAnchors(
            4, 0, 20_000_000, 600_000,
            (1481, 783), (1692, 782), (1270, 783), (1646, 996), Evidence(),
        )
        expected = (
            # (highest, seconds, draft, remaining, has_confirm, own_offer)
            (0, 29, 600_000, 5, True, None),
            (5_600_000, 11, 5_600_000, 4, False, 5_600_000),
            (0, 29, 600_000, 5, True, None),
            (0, 29, 600_000, 5, True, None),
        )
        read_line = lambda crop, threshold: self.ocr.run_ocr_single_line(crop, threshold=threshold)
        # 先预热 1 帧消除首次 ONNX Runtime 会话调度抖动。
        with np.load(FIXTURE_NPZ) as npz:
            warm = _assemble_canvas_from_fixture(npz, 0)
            read_final_fast_view(warm, anchors, read_line)
            latencies_ms: list[float] = []
            for idx, (exp_high, exp_sec, exp_draft, exp_rem, exp_conf, exp_own) in enumerate(expected):
                canvas = _assemble_canvas_from_fixture(npz, idx)
                t0 = perf_counter()
                fv = read_final_fast_view(canvas, anchors, read_line)
                latencies_ms.append((perf_counter() - t0) * 1000.0)
                self.assertIsNotNone(fv, f'第 {idx} 帧真实 ROI 解析失败')
                self.assertEqual(fv.highest, exp_high)
                self.assertEqual(fv.seconds, exp_sec)
                self.assertEqual(fv.draft, exp_draft)
                self.assertEqual(fv.remaining, exp_rem)
                self.assertEqual(fv.confirm is not None, exp_conf)
                self.assertEqual(fv.own_offer, exp_own)
                self.assertTrue(fv.leader_is_self)
        self.assertLess(max(latencies_ms), 35.0, f'单帧 ROI 耗时偏高: {latencies_ms}')

    def test_real_full_screenshots_parity_and_settlement_safety_if_present(self) -> None:
        if not REPLAY_DIR.is_dir():
            return
        names = (
            'M01-192003-279-R4-final-cap.png',
            'M01-192021-465-R4-bid-5600000.png',
            'M02-192259-351-R2-final-cap.png',
            'M03-192905-652-R4-final-cap.png',
        )
        read_line = lambda crop, threshold: self.ocr.run_ocr_single_line(crop, threshold=threshold)
        frozen_confirm = (1646, 996)
        for name in names:
            path = REPLAY_DIR / name
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            tm = self.ocr.run_ocr(rgb, threshold=0.67)
            words = [Text(t, m.center.x, m.center.y) for t, ms in tm.items() for m in ms.arr]
            rv = read_view(
                words, rgb,
                lambda r=rgb: read_line(r[271:313, 1543:1710], 0.80),
                lambda r=rgb: read_line(r[41:85, 930:984], 0.80),
                lambda r=rgb: read_line(r[162:209, 1508:1670], 0.75),
            )
            anchors = FinalRoiAnchors(
                rv.round_no, rv.spend, rv.balance, rv.starting,
                rv.add, rv.add_large, rv.subtract, rv.confirm or frozen_confirm, rv.evidence,
            )
            fv = read_final_fast_view(rgb, anchors, read_line)
            self.assertIsNotNone(fv, name)
            for field in ('highest', 'seconds', 'draft', 'remaining', 'add', 'add_large', 'subtract', 'confirm', 'leader_is_self', 'own_offer'):
                self.assertEqual(getattr(fv, field), getattr(rv, field), f'{name}.{field}')

        # 结算页切换必须返回 None 触发全屏 OCR。
        sett = REPLAY_DIR / 'M01-192035-398-settlement.png'
        if sett.is_file():
            sett_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(sett.read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            anchors = FinalRoiAnchors(4, 0, 20_000_000, 600_000, (1481, 783), (1692, 782), (1270, 783), frozen_confirm, Evidence())
            self.assertIsNone(read_final_fast_view(sett_rgb, anchors, read_line))


if __name__ == '__main__':
    unittest.main()
