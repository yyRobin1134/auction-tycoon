import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.clue_policy import assess_clue
from auction_tycoon.facts import (
    Fact, assessed_clue, parse_fact_detail, parse_fact_details, question_metric, validate_fact,
)
from auction_tycoon.simulator import compare_strategies, load_backtest_cases, load_recorded_matches
from auction_tycoon.valuation import (
    highest_outline_candidates, load_catalog, possible_highest_grades, simulate_board_scenarios,
)
from auction_tycoon.voi import _partition_keys_for_clue, build_voi_context, evaluate_clue_voi
from tools.data_paths import configured_data_path


# 实盘 07:04:30 的工业物资盘面，依次记录行、列、宽、高、品质。
INDUSTRIAL_BOARD_070430 = (
    (0, 8, 2, 3, 'A'),
    (3, 4, 1, 2, 'A'),
    (6, 5, 2, 1, 'A'),
    (6, 11, 1, 1, 'A'),
    (7, 0, 2, 3, 'S'),
    (7, 2, 1, 2, 'A'),
    (7, 8, 1, 1, 'A'),
    (7, 11, 1, 2, 'A'),
    (8, 3, 1, 2, 'A'),
    (8, 4, 1, 1, 'A'),
    (9, 2, 1, 1, 'A'),
    (9, 5, 2, 1, 'A'),
)


class Test129D1ToD5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()

    def test_d1_compact_buckets_monotonicity_and_0704_trigger(self) -> None:
        board_ind = tuple(
            BoardItem(
                row, col, width, height, width * height, grade, '工业物资',
                tuple((r, c) for r in range(row, row + height) for c in range(col, col + width)),
                True, False,
            )
            for row, col, width, height, grade in INDUSTRIAL_BOARD_070430
        )
        dist = simulate_board_scenarios(board_ind, (), self.catalog)
        ctx = build_voi_context(dist, self.catalog)

        ev_audio = evaluate_clue_voi('显示音像文件类藏品的轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_c = evaluate_clue_voi('随机显示1件最高价值的藏品的品类', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_g = evaluate_clue_voi('随机显示1件最高价值的藏品的品质', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_o = evaluate_clue_voi('随机显示1件最高价值的藏品的轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_gc = evaluate_clue_voi('随机显示1件最高价值的藏品的品质和品类', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_go = evaluate_clue_voi('随机显示1件最高价值的藏品的品质和轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_oc = evaluate_clue_voi('随机显示1件最高价值的藏品的轮廓和品类', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_ogc = evaluate_clue_voi('随机显示1件最高价值的藏品的轮廓、品质和品类', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_full = evaluate_clue_voi('随机显示1件最高价值的藏品的完整信息', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)

        self.assertGreater(ev_full.voi, 40_000)
        self.assertGreaterEqual(ev_full.voi, ev_audio.voi)
        self.assertGreaterEqual(ev_full.voi, ev_ogc.voi)
        self.assertGreaterEqual(ev_ogc.voi, max(ev_go.voi, ev_gc.voi, ev_oc.voi))
        self.assertGreaterEqual(ev_go.voi, max(ev_g.voi, ev_o.voi))
        self.assertGreaterEqual(ev_gc.voi, max(ev_g.voi, ev_c.voi))
        self.assertGreaterEqual(ev_oc.voi, max(ev_o.voi, ev_c.voi))

        keys_full, _, _ = _partition_keys_for_clue('随机显示1件最高价值的藏品的完整信息', dist, board_ind, (), ctx)
        self.assertLessEqual(len(set(keys_full)), 12)

        ev_hq_full = evaluate_clue_voi('随机显示1件最高品质藏品的完整信息', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_hq_shape = evaluate_clue_voi('随机显示1件最高品质藏品的轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_hq_cells = evaluate_clue_voi('随机1件最高品质藏品的占格数为?格', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        self.assertGreaterEqual(ev_hq_full.voi, ev_hq_shape.voi)
        self.assertGreaterEqual(ev_hq_shape.voi, ev_hq_cells.voi)

        ev_mc_full = evaluate_clue_voi('随机1件占格最多藏品的完整信息', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_mc_go = evaluate_clue_voi('随机1件占格最多藏品的品质和轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        ev_mc_o = evaluate_clue_voi('随机1件占格最多藏品的轮廓', 6_000, dist, board_ind, (), self.catalog, context=ctx, round_no=1)
        self.assertGreaterEqual(ev_mc_full.voi, ev_mc_go.voi)
        self.assertGreaterEqual(ev_mc_go.voi, ev_mc_o.voi)

    def test_d2_bidirectional_highest_grade_z_constraint(self) -> None:
        board_no_z = (
            BoardItem(0, 0, 2, 2, 4, 'S', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 2, 2, 4, None, None, ((2, 0), (2, 1), (3, 0), (3, 1)), True, False, highest_quality=True),
        )
        facts_hg_z = (Fact('grade', 'Z', 'highest_grade', 1),)
        top_grades = possible_highest_grades(board_no_z, facts_hg_z)
        self.assertEqual(top_grades, ('Z',))
        cands = highest_outline_candidates(board_no_z[1], top_grades, self.catalog)
        self.assertTrue(cands)
        self.assertTrue(all(row.grade == 'Z' for row in cands))

        board_only_a = (
            BoardItem(0, 0, 2, 2, 4, 'A', '工业物资', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 2, 2, 4, 'B', '日用服饰', ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
        )
        dist = simulate_board_scenarios(board_only_a, facts_hg_z, self.catalog)
        tot_z = ((dist.qualities == 'Z').sum(axis=1) if dist.qualities.shape[1] else 0) + dist.unseen_z_count
        self.assertEqual(int((tot_z == 0).sum()), 0)
        self.assertEqual(float(dist.weights[tot_z == 0].sum()), 0.0)

    def test_d3_hidden_z_and_s_deficit_signals_and_no_empty_all_trap(self) -> None:
        board_0z = tuple(
            BoardItem(r, 0, 2, 2, 4, 'B', '日用服饰', ((r, 0), (r, 1), (r + 1, 0), (r + 1, 1)), True, False)
            for r in (0, 2, 4)
        )
        facts_z2 = (Fact('grade', 'Z', 'count', 2),)
        dist_z2 = simulate_board_scenarios(board_0z, facts_z2, self.catalog)
        ctx_z2 = build_voi_context(dist_z2, self.catalog)
        for text in (
            '所有z级藏品的总价值为',
            '所有z级藏品的平均单件价值为',
            '所有z级藏品的总占格数为?格',
            '随机显示1件最高品质藏品的轮廓',
            '随机显示1件最高品质的藏品的完整信息',
            '随机1件最高品质藏品的占格数为?格',
            '随机1件最高品质藏品的价值为',
            '随机显示1件最高价值的藏品的完整信息',
        ):
            ev = evaluate_clue_voi(text, 6_000, dist_z2, board_0z, facts_z2, self.catalog, context=ctx_z2, round_no=2)
            self.assertTrue(ev.supported, text)
            self.assertGreater(ev.voi, 20_000, f'{text}: {ev}')

        # Z=0, S count=6, 0 S on board
        facts_s6 = (Fact('grade', 'Z', 'count', 0), Fact('grade', 'S', 'count', 6))
        dist_s6 = simulate_board_scenarios(board_0z, facts_s6, self.catalog)
        ctx_s6 = build_voi_context(dist_s6, self.catalog)
        for text in (
            '随机显示1件最高品质藏品的轮廓',
            '随机显示1件最高品质藏品的完整信息',
            '随机1件最高品质藏品的占格数为?格',
            '随机1件最高品质藏品的价值为',
        ):
            ev = evaluate_clue_voi(text, 6_000, dist_s6, board_0z, facts_s6, self.catalog, context=ctx_s6, round_no=2)
            self.assertTrue(ev.supported, text)
            self.assertGreater(ev.voi, 4_000, f'{text}: {ev}')

        # When top Z items are fully accounted and revealed with exact prices, known checks still yield VOI=0
        settled_z = (
            BoardItem(0, 0, 2, 2, 4, 'Z', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, True, 1_050_000),
        )
        facts_z1 = (Fact('grade', 'Z', 'count', 1),)
        dist_z1 = simulate_board_scenarios(settled_z, facts_z1, self.catalog)
        for text in ('随机显示1件最高品质藏品的轮廓', '随机显示1件最高品质的藏品的完整信息', '随机1件最高品质藏品的占格数为?格', '随机1件最高品质藏品的价值为'):
            self.assertEqual(evaluate_clue_voi(text, 6_000, dist_z1, settled_z, facts_z1, self.catalog, round_no=2).voi, 0)

    def test_d4_empty_complete_category_double_q_and_multi_cat_revealed(self) -> None:
        board = (
            BoardItem(0, 0, 2, 2, 4, 'S', '工业物资', ((0, 0), (0, 1), (1, 0), (1, 1)), True, False),
            BoardItem(2, 0, 2, 2, 4, 'A', '日用服饰', ((2, 0), (2, 1), (3, 0), (3, 1)), True, False),
        )
        facts_emp = (Fact('category', '珠宝饰品', 'complete', 1),)
        dist_emp = simulate_board_scenarios(board, facts_emp, self.catalog)
        self.assertIn('珠宝饰品', dist_emp.complete_categories)
        self.assertIn('珠宝饰品', dist_emp.closed_categories)
        for text in ('显示珠宝饰品类藏品的轮廓', '珠宝饰品类藏品的总价值为', '珠宝饰品类藏品的平均单件价值为'):
            ev = evaluate_clue_voi(text, 6_000, dist_emp, board, facts_emp, self.catalog, round_no=2)
            self.assertEqual(ev.voi, 0, f'{text}: {ev}')

        # Double question mark ??
        self.assertEqual(question_metric('所有c级藏品的总数量为??件'), 'count')
        ev_qq = evaluate_clue_voi('所有c级藏品的总数量为??件', 6_000, dist_emp, board, facts_emp, self.catalog, round_no=2)
        self.assertTrue(ev_qq.supported)
        self.assertEqual(ev_qq.kind, 'grade_C_count')

        # Dual/single revealed category attrs (not complete without 轮廓/完整信息)
        parsed = parse_fact_details('已揭示工业物资、珠宝饰品品类下全部藏品的品质与品类信息')
        self.assertEqual(
            tuple(p.fact for p in parsed),
            (
                Fact('category', '工业物资', 'attrs_revealed', 1),
                Fact('category', '珠宝饰品', 'attrs_revealed', 1),
            ),
        )
        for pf in parsed:
            self.assertIsNone(validate_fact(pf.fact, self.catalog, board))
        self.assertEqual(assessed_clue('已揭示工业物资、珠宝饰品品类下全部藏品的品质与品类信息', (), 40)[0], 0)
        self.assertEqual(assess_clue('已揭示工业物资、珠宝饰品品类下全部藏品的品质与品类信息', 40, board, (), None, self.catalog, 40_000)[0], 0)
        self.assertEqual(evaluate_clue_voi('已揭示工业物资、珠宝饰品品类下全部藏品的品质与品类信息', 6_000, dist_emp, board, (), self.catalog, round_no=2).voi, 0)
        self.assertIsNotNone(parse_fact_detail('已揭示音像文件品类下全部藏品的完整信息'))

    def test_d5_live_arch_zero_unsafe_and_100_pct_clue_coverage(self) -> None:
        arch_cases = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')
        comp_arch = compare_strategies(arch_cases, self.catalog)
        self.assertEqual(comp_arch['ev_optimal'].unsafe_count, 0)
        self.assertGreaterEqual(comp_arch['ev_optimal'].total_profit, 12_000_000)

        m_dir = configured_data_path('matches')
        if m_dir is not None and m_dir.is_dir():
            live_cases = load_recorded_matches(m_dir)
            comp_live = compare_strategies(live_cases, self.catalog)
            self.assertEqual(comp_live['ev_optimal'].unsafe_count, 0)
            unique_texts = set()
            for p in sorted(m_dir.glob('*.json')):
                d = json.loads(p.read_text(encoding='utf-8'))
                for ev in (d.get('clue_events') or []):
                    for c in (ev.get('cards') or []):
                        t = str(c.get('title') or c.get('text') or '').strip()
                        if t and t != '未识别':
                            unique_texts.add(t)
                    for c in ((ev.get('extra_rankings') or {}).get('voi') or []):
                        t = str(c.get('text') or '').strip()
                        if t and t != '未识别':
                            unique_texts.add(t)
            d_sample = simulate_board_scenarios(live_cases[0].board, (), self.catalog)
            unsup = [
                t for t in sorted(unique_texts)
                if not evaluate_clue_voi(t, 4_000, d_sample, live_cases[0].board, (), self.catalog, round_no=1).supported
            ]
            self.assertEqual(unsup, [])


if __name__ == '__main__':
    unittest.main()
