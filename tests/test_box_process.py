import json
from pathlib import Path
import unittest

import numpy as np

from tools.audit_box_process import audit, catalog_groups, hypotheses, shuffle_chance, simulate


class BoxProcessTests(unittest.TestCase):
    def setUp(self):
        self.catalog = json.loads((Path(__file__).resolve().parents[1]/'auction_tycoon/catalog.json').read_bytes())
        self.items = [dict(row=k//12, col=k%12, width=1, height=1, grade=grade, price=100)
                      for k, grade in enumerate('ACBCBC')]

    def test_permutation_conditioned_on_shape(self):
        self.assertAlmostEqual(shuffle_chance(self.items), 1/3)
        separated = [dict(self.items[0], height=2)] + self.items[1:]
        self.assertEqual(shuffle_chance(separated), 1.)
        self.assertEqual(shuffle_chance(self.items[:3]), 0.)

    def test_probabilities_and_geometric_support(self):
        groups = catalog_groups(self.catalog)
        grades = dict(C=1, B=2, A=3, S=4, Z=5)
        for legal in [(0,), (0, 1, 2, 4), tuple(range(9))]:
            for probs in hypotheses(groups, grades, legal).values():
                self.assertAlmostEqual(float(probs.sum()), 1.)
                for k in set(range(9))-set(legal):
                    self.assertFalse(np.any(probs[:, k]))

    def test_chronology_and_sampling(self):
        items = self.items*15
        rows = [dict(stamp='1', items=items, actual=4_000_000)]
        with self.assertRaises(ValueError):
            audit(rows+rows, 1, 2, 4)
        with self.assertRaises(ValueError):
            audit(rows+[dict(rows[0], stamp='2')], 1, 2, 4)
        a = list(simulate(rows, self.catalog, 4, 83, 1500))
        self.assertEqual(a, list(simulate(rows, self.catalog, 4, 83, 1500)))
        self.assertEqual(len(a), 4)
