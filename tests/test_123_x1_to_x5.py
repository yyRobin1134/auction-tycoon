import json
from pathlib import Path
import sys
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.data_paths import configured_data_path

from auction_tycoon.app import AuctionApp, PendingAdjustment, PendingBid, final_prestep_target
from auction_tycoon.board import BoardItem, close_enclosed_dashed_items, read_board
from auction_tycoon.config import AuctionConfig
from auction_tycoon.screen import Evidence, FinalRoiAnchors, View
from auction_tycoon.strategy import BID_STEP, STARTING_BID


def _make_app(data_dir: Path, clicks: list[tuple[int, int]]):
    class DummyWin:
        is_win_active = True

    class DummyCtrl:
        is_game_window_ready = True
        background_mode = False
        game_win = DummyWin()

    class DummyRunCtx:
        is_context_pause = False
        is_context_stop = False

    class DummyOcr:
        @staticmethod
        def run_ocr(*args, **kwargs):
            return {}

        @staticmethod
        def run_ocr_single_line(*args, **kwargs):
            return ''

    class DummyCtx:
        controller = DummyCtrl()
        run_context = DummyRunCtx()
        ocr = DummyOcr()

        @staticmethod
        def get_plugin_data_dir(app_id: str) -> Path:
            return data_dir

    app = AuctionApp(DummyCtx(), AuctionConfig(0, 'auction_tycoon'))
    app.handle_init()
    app.click = lambda pt, ts: clicks.append(pt) or True
    return app


def _draw_solid_bevel_board() -> np.ndarray:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Satisfy _board_frame median grayscale thresholds in board.py
    img[230:237, 265:1082] = (100, 100, 100)
    img[238:917, 260:266] = (70, 70, 70)
    img[238:917, 1082:1088] = (110, 110, 110)
    img[300:800, 250:258] = (120, 120, 120)
    img[918:925, 265:1082] = (90, 90, 90)
    return img


def _draw_s_tile(img: np.ndarray, row: int, col: int, *, solid: bool) -> None:
    x = round(270 + 67.7 * col)
    y = round(240 + 67.8 * row)
    x2 = round(270 + 67.7 * (col + 1)) - 5
    y2 = round(240 + 67.8 * (row + 1)) - 5
    # S-grade HSV in read_board: hue in (15, 38), sat > 100, val > 55 -> golden RGB
    img[y:y2 + 1, x:x2 + 1] = (165, 132, 35)
    bright = (255, 215, 70)
    if solid:
        img[y:y + 4, x:x2 + 1] = bright
        img[y2 - 3:y2 + 1, x:x2 + 1] = bright
        img[y:y2 + 1, x:x + 4] = bright
        img[y:y2 + 1, x2 - 3:x2 + 1] = bright
    else:
        # Dashed border (~70% coverage on top/left >= 0.55 and < 0.90)
        for ox in range(9, 41):
            img[y:y + 4, x + ox] = bright
        for oy in range(9, 41):
            img[y + oy, x:x + 4] = bright


class Test123X1ToX5(unittest.TestCase):
    def test_x1_reconcile_final_bid_fast_overbid_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            ev = Evidence(board_low=6_000_000, board_prediction=7_000_000, board_bid_value=6_500_000, board_cells=80)

            def _view(highest: int, own_offer: int = 3_100_000, remaining: int = 4) -> View:
                return View(
                    'final', ev, round_no=4, seconds=6, spend=34_000, balance=20_000_000,
                    highest=highest, starting=STARTING_BID, draft=4_600_000, remaining=remaining,
                    own_offer=own_offer, leader_is_self=False,
                    add=(100, 100), subtract=(101, 101), confirm=(300, 300),
                )

            now = 1000.0
            # 1) Normal ~390ms deduction window (< 0.65s): must NOT falsely cancel pending bid
            app.final_remaining = 3
            app.pending_bid = PendingBid(amount=4_100_000, remaining=4, sent_at=now - 0.45, own_before=3_100_000)
            self.assertFalse(app.reconcile_final_bid(app.pending_bid, _view(4_600_000), _view(4_600_000), now))
            self.assertIsNotNone(app.pending_bid)
            self.assertEqual(app.final_remaining, 3)

            # 2) Strictly beaten (view.highest > sent.amount) at 0.70s (>= 0.65s): immediately recovers
            app.pending_bid = PendingBid(amount=4_100_000, remaining=4, sent_at=now - 0.70, own_before=3_100_000)
            self.assertTrue(app.reconcile_final_bid(app.pending_bid, _view(4_600_000), _view(4_600_000), now))
            self.assertIsNone(app.pending_bid)
            self.assertEqual(app.final_remaining, 4)
            self.assertEqual(app.rejected_final_price, 4_100_000)

            # 3) Equal highest (view.highest == sent.amount): waits at 0.70s, recovers at 0.82s (>= 0.80s)
            app.final_remaining = 3
            app.pending_bid = PendingBid(amount=4_600_000, remaining=4, sent_at=now - 0.70, own_before=3_100_000)
            self.assertFalse(app.reconcile_final_bid(app.pending_bid, _view(4_600_000), _view(4_600_000), now))
            app.pending_bid = PendingBid(amount=4_600_000, remaining=4, sent_at=now - 0.82, own_before=3_100_000)
            self.assertTrue(app.reconcile_final_bid(app.pending_bid, _view(4_600_000), _view(4_600_000), now))
            self.assertIsNone(app.pending_bid)
            self.assertEqual(app.final_remaining, 4)
            self.assertEqual(app.rejected_final_price, 4_600_000)

    def test_x2_prestep_defaults_to_two_steps_unless_recent_triple_jump_low_rem(self) -> None:
        # Pure helper boundary checks
        self.assertEqual(final_prestep_target(2_600_000, 6_600_000, 2_600_000, 4, 10, True, True), 3_600_000)
        self.assertEqual(final_prestep_target(2_600_000, 6_600_000, 2_600_000, 2, 8, False, True), 3_600_000)
        self.assertEqual(final_prestep_target(3_600_000, 6_600_000, 3_600_000, 2, 8, True, True), 5_600_000)

        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            ev = Evidence(board_low=7_000_000, board_prediction=8_100_000, board_bid_value=7_200_000, board_cells=84)
            # Replicate 14:37:05: rival had an early +100w jump, then a normal +50w jump; we lead at 2.6M with rem=4
            app.recorder.rival_bids.extend([
                {'at': '14:41:48.000', 'seconds': 15, 'amount': 1_100_000},
                {'at': '14:41:50.000', 'seconds': 13, 'amount': 2_100_000},
                {'at': '14:41:51.000', 'seconds': 12, 'amount': 2_600_000},
            ])
            view = View(
                'final', ev, round_no=4, seconds=10, spend=34_000, balance=20_000_000,
                highest=2_600_000, starting=STARTING_BID, draft=2_600_000, remaining=4,
                own_offer=2_600_000, leader_is_self=True,
                add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
            )
            with patch('auction_tycoon.app.sleep'):
                app.handle_final(view, view, monotonic())
            self.assertEqual(clicks, [(100, 100), (100, 100)])
            self.assertIsNotNone(app.pending_adjustment)
            self.assertEqual(app.pending_adjustment.expected, 3_600_000)

            # Now test remaining <= 2 AND most recent jump >= 3 * BID_STEP (+150w) -> uses add_large (+200w)
            clicks.clear()
            app.pending_adjustment = None
            app.recorder.rival_bids.append({'at': '14:41:55.000', 'seconds': 8, 'amount': 4_100_000})
            view2 = View(
                'final', ev, round_no=4, seconds=7, spend=34_000, balance=20_000_000,
                highest=4_100_000, starting=STARTING_BID, draft=4_100_000, remaining=2,
                own_offer=4_100_000, leader_is_self=True,
                add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
            )
            with patch('auction_tycoon.app.sleep'):
                app.handle_final(view2, view2, monotonic())
            self.assertEqual(clicks, [(200, 200)])
            self.assertEqual(app.pending_adjustment.expected, 6_100_000)

    def test_x3_multi_step_burst_clicks_and_drop_click_resync_without_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            # cap = 6,244,000 - 144,000 - 500,000 = 5,600,000 (cannot use add_large from 4.1M -> 6.1M > 5.6M)
            ev = Evidence(board_low=6_244_000, board_prediction=6_500_000, board_bid_value=6_244_000, board_cells=80)

            def _view(highest: int, draft: int, own_offer: int = 3_600_000) -> View:
                return View(
                    'final', ev, round_no=4, seconds=6, spend=44_000, balance=20_000_000,
                    highest=highest, starting=STARTING_BID, draft=draft, remaining=4,
                    own_offer=own_offer, leader_is_self=False,
                    add=(100, 100), subtract=(101, 101), add_large=(200, 200), confirm=(300, 300),
                )

            v_chase = _view(5_100_000, 4_100_000)
            with patch('auction_tycoon.app.sleep') as mock_sleep:
                app.handle_final(v_chase, v_chase, monotonic())
            # 3 steps (4.1M -> 5.6M) sent in a single turn with 2 inter-click sleeps of 0.045s
            self.assertEqual(clicks, [(100, 100), (100, 100), (100, 100)])
            self.assertEqual(mock_sleep.call_count, 2)
            self.assertIsNotNone(app.pending_adjustment)
            self.assertEqual((app.pending_adjustment.before, app.pending_adjustment.expected), (4_100_000, 5_600_000))

            # Simulate 1 dropped click: game settles at 5,100,000 instead of 5,600,000 after 0.80s
            clicks.clear()
            app.pending_adjustment = PendingAdjustment(4_100_000, 5_600_000, 5_100_000, monotonic() - 0.80, False)
            v_partial = _view(5_100_000, 5_100_000)
            app.handle_final(v_partial, v_partial, monotonic())
            self.assertFalse(app.final_locked)
            # Confirm must NOT be clicked; remaining +500k click is sent immediately
            self.assertEqual(clicks, [(100, 100)])
            self.assertEqual((app.pending_adjustment.before, app.pending_adjustment.expected), (5_100_000, 5_600_000))

            # Reverse -2 steps: draft 5,600,000 while target is 4,600,000
            clicks.clear()
            app.pending_adjustment = None
            v_down = _view(4_100_000, 5_600_000)
            with patch('auction_tycoon.app.sleep'):
                app.handle_final(v_down, v_down, monotonic())
            self.assertEqual(clicks, [(101, 101), (101, 101)])
            self.assertEqual((app.pending_adjustment.before, app.pending_adjustment.expected), (5_600_000, 4_600_000))

    def test_x4_bid_rejection_single_frame_close_and_fast_wait(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clicks: list[tuple[int, int]] = []
            app = _make_app(Path(tmp), clicks)
            app.final_anchors = FinalRoiAnchors(4, 44_000, 20_000_000, STARTING_BID, (100, 100), None, (101, 101), (300, 300), Evidence())
            app.pending_bid = PendingBid(amount=3_600_000, remaining=4, sent_at=monotonic() - 0.5, own_before=2_600_000)
            app.previous = View('final', Evidence(), round_no=4, bid_rejected=False)
            rej_view = View('final', Evidence(), round_no=4, bid_rejected=True, detail_close=(900, 800))
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            app.screenshot = lambda: blank
            with patch('auction_tycoon.app.read_final_fast_view', return_value=None), \
                 patch('auction_tycoon.app.read_view', return_value=rej_view), \
                 patch.object(app, 'round_wait', wraps=app.round_wait) as mock_wait:
                app.read_auction()
            self.assertEqual(clicks, [(900, 800)])
            self.assertTrue(app.bid_dialog_closed)
            self.assertIsNone(app.final_anchors)
            self.assertEqual(app.rejected_final_price, 3_600_000)
            mock_wait.assert_called_once_with(wait_round_time=0.08)

    def test_x5_enclosed_1x1_dashed_geometry_closure_and_read_board_pixels(self) -> None:
        # 1) Direct geometry closure on corner + solid-surrounded + unclosed + paired-dashed cases
        corner_dashed = BoardItem(0, 0, None, None, None, 'C', '珠宝饰品', ((0, 0),), False, False)
        wall_r = BoardItem(0, 1, 1, 1, 1, 'S', '收藏纪念', ((0, 1),), True, False)
        wall_d = BoardItem(1, 0, 1, 1, 1, 'A', '工业物资', ((1, 0),), True, False)

        # Paired dashed cells surrounded by solids must NOT treat each other as walls
        pair_a = BoardItem(5, 5, None, None, None, 'S', '收藏纪念', ((5, 5),), False, False)
        pair_b = BoardItem(5, 6, None, None, None, 'S', '收藏纪念', ((5, 6),), False, False)
        pair_walls = (
            BoardItem(4, 5, 2, 1, 2, 'A', '工业物资', ((4, 5), (4, 6)), True, False),
            BoardItem(6, 5, 2, 1, 2, 'A', '工业物资', ((6, 5), (6, 6)), True, False),
            BoardItem(5, 4, 1, 1, 1, 'A', '工业物资', ((5, 4),), True, False),
            BoardItem(5, 7, 1, 1, 1, 'A', '工业物资', ((5, 7),), True, False),
        )
        res = close_enclosed_dashed_items((corner_dashed, wall_r, wall_d, pair_a, pair_b, *pair_walls))
        by_cell = {it.visible_cells[0]: it for it in res if len(it.visible_cells) == 1}
        self.assertTrue(by_cell[(0, 0)].outline_confirmed)
        self.assertEqual((by_cell[(0, 0)].width, by_cell[(0, 0)].height, by_cell[(0, 0)].cells), (1, 1, 1))
        self.assertFalse(by_cell[(5, 5)].outline_confirmed)
        self.assertIsNone(by_cell[(5, 5)].cells)
        self.assertFalse(by_cell[(5, 6)].outline_confirmed)

        # 2) Replay full 14:37:05 board if local match file exists
        m1437 = configured_data_path('matches', '20261206_143705.json')
        if m1437 is not None and m1437.is_file():
            raw_board = json.loads(m1437.read_text(encoding='utf-8'))['final_snapshots'][-1]['board']
            items = tuple(
                BoardItem(
                    it['row'], it['col'], it['width'], it['height'], it['cells'],
                    it['grade'], it['category'], tuple(tuple(c) for c in it['visible_cells']),
                    it['outline_confirmed'], it['revealed'],
                )
                for it in raw_board
            )
            closed_1437 = close_enclosed_dashed_items(items)
            cell_map = {it.visible_cells[0]: it for it in closed_1437 if len(it.visible_cells) == 1}
            self.assertTrue(cell_map[(2, 5)].outline_confirmed)
            self.assertEqual(cell_map[(2, 5)].cells, 1)
            self.assertTrue(cell_map[(4, 1)].outline_confirmed)
            self.assertEqual(cell_map[(4, 1)].cells, 1)
            self.assertFalse(cell_map[(3, 9)].outline_confirmed)
            self.assertFalse(cell_map[(6, 3)].outline_confirmed)

        # 3) Pixel-level end-to-end check inside read_board()
        img = _draw_solid_bevel_board()
        _draw_s_tile(img, 0, 0, solid=False)  # enclosed by border(top/left) + solid (0,1) & (1,0)
        _draw_s_tile(img, 0, 1, solid=True)
        _draw_s_tile(img, 1, 0, solid=True)
        _draw_s_tile(img, 5, 5, solid=False)  # open neighbors -> stays dashed
        parsed = read_board(img)
        parsed_map = {it.visible_cells[0]: it for it in parsed}
        self.assertEqual(set(parsed_map), {(0, 0), (0, 1), (1, 0), (5, 5)})
        self.assertTrue(parsed_map[(0, 0)].outline_confirmed)
        self.assertEqual((parsed_map[(0, 0)].width, parsed_map[(0, 0)].height, parsed_map[(0, 0)].cells), (1, 1, 1))
        self.assertFalse(parsed_map[(5, 5)].outline_confirmed)
        self.assertIsNone(parsed_map[(5, 5)].cells)


if __name__ == '__main__':
    unittest.main()
