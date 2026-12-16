import random
import unittest

import numpy as np

from tools.audit_generation_rules import (
    SHAPES, crossing, draw, fit, live_counts, loss, pairs, replay,
)


class GenerationRulesTests(unittest.TestCase):
    def test_packed_draws_replay_even_when_unsorted(self):
        rng = random.Random(1)
        rows = []
        for area in range(90, 119):
            items = draw(area, np.ones(len(SHAPES)), rng)
            self.assertEqual(sum(i['width'] * i['height'] for i in items), area)
            self.assertEqual(len(list(replay(items[::-1]))), len(items))
            rows.append(dict(items=items))
        w = fit(rows)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue(np.isfinite(loss(rows, w)))

    def test_reject_gap_overlap_and_wrap(self):
        item = dict(row=0, col=0, width=1, height=1)
        for col in [0, 2, 12]:
            with self.assertRaises(ValueError):
                list(replay([item, dict(item, col=col)]))

    def test_threshold_strict_crossing(self):
        # At 90, the second board could already reach 90 before its last piece.
        report = crossing([[45, 45], [45, 45, 45]])
        self.assertEqual(report['best'], 1)
        self.assertEqual(report['incompatible_at_min'], 1)

    def test_matching_requires_same_orientation(self):
        first = dict(row=0, col=0, width=1, height=2, price=10)
        items = [dict(first, col=5, price=5, ambiguous=True),
                 dict(first, col=2, width=2, height=1, price=20), first]
        self.assertEqual(pairs(dict(items=items), False), [(10, 5)])
        self.assertEqual(pairs(dict(items=items), True), [])

    def test_only_last_six_known_grades(self):
        board = [dict(row=0, col=j, grade=g) for j, g in enumerate('BCBAASS')]
        board.append(dict(row=1, col=0, grade=None))
        self.assertEqual(live_counts(dict(board=board[::-1], actual=99)), 'one_two')
        self.assertEqual(live_counts(dict(board=board[:5])), 'unknown')
        self.assertEqual(live_counts(dict(board=board[:6])), 'three_plus')
