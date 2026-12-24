import random
import unittest

import numpy as np

from tools.audit_repeat_layouts import (audit, compatible, historical_layout, remask,
                                       retrieve, signature)


def example(price=100):
    items = [dict(row=0, col=i, width=1, height=1, grade='A', category='x',
                  price=price, ambiguous=False) for i in range(8)]
    return {'stamp': '1', 'items': items, 'actual': price*8}


def observed(row):
    return [dict(row=i['row'], col=i['col'], width=1, height=1,
                 grade='A', category='x', outline_confirmed=True,
                 visible_cells=[[i['row'], i['col']]], exact_price=None)
            for i in row['items']]


class RepeatAuditTest(unittest.TestCase):
    def test_matching_requires_strong_unique_consistent_evidence(self):
        row = example()
        layout = historical_layout(row)
        board = observed(row)
        self.assertEqual(retrieve(board, [(layout, 800)]), (layout, 800))
        self.assertIsNone(retrieve(board[:7], [(layout, 800)]))
        self.assertIsNone(retrieve(board, [(layout, 800), (layout, 800)]))
        for field, value in [('grade', 'S'), ('category', 'other'), ('width', 2),
                             ('exact_price', 200), ('cells', 4), ('visible_cells', [[2, 0]])]:
            changed = [dict(i) for i in board]
            changed[0][field] = value
            self.assertFalse(compatible(changed, layout), field)

    def test_ambiguous_and_overlapping_history_rejected(self):
        self.assertIsNone(historical_layout(dict(example(), actual=1)))
        row = example()
        row['items'][0]['ambiguous'] = True
        self.assertIsNone(historical_layout(row))
        row = example()
        row['items'][0]['width'] = 2
        self.assertIsNone(historical_layout(row))

    def test_remask_is_deterministic_and_exposes_false_match(self):
        first, other = example(100), example(200)
        board = remask(other, random.Random(4))
        self.assertEqual(board, remask(other, random.Random(4)))
        candidate = historical_layout(first)
        # Different hidden prices are deliberately indistinguishable to this mask.
        self.assertIsNotNone(retrieve(board, [(candidate, 800)]))
        self.assertNotEqual(signature(candidate), signature(historical_layout(other)))

    def test_audit_requires_strict_chronology_and_matching_baseline(self):
        rows = []
        for i in range(409):
            row = example()
            row.update(stamp=f'{i:04}', f={'board': observed(row)})
            rows.append(row)
        pairs = {217: np.tile([800, 900, 900], (72, 1)),
                 289: np.tile([800, 900, 900], (120, 1))}
        report = audit(rows, pairs)
        # First row has no history; second matches; then multiple candidates reject.
        self.assertEqual(report['all_live_matches'], 1)
        self.assertEqual(report['windows']['217']['coverage'], 0)
        pairs[217][0, 0] = 801
        with self.assertRaisesRegex(ValueError, 'baseline mismatch'):
            audit(rows, pairs)
        rows[1]['stamp'] = rows[0]['stamp']
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            audit(rows, pairs)


if __name__ == '__main__':
    unittest.main()
