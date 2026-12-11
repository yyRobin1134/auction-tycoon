import unittest

import numpy as np

from tools.audit_visible_item_values import align, quantile_index


def item(row, col, width, height):
    return {'row': row, 'col': col, 'width': width, 'height': height,
            'cells': width * height, 'outline_confirmed': True,
            'visible_cells': [[r, c] for r in range(row, row + height)
                              for c in range(col, col + width)]}


class AttributionGeometryTests(unittest.TestCase):
    def test_exact_position_and_orientation_only(self):
        board = [item(0, 0, 2, 1), item(1, 0, 1, 2)]
        settlement = [item(0, 0, 2, 1), item(1, 0, 2, 1)]
        self.assertEqual(align(board, settlement), {0: 0})

    def test_split_or_duplicate_does_not_assign_price(self):
        self.assertEqual(align([item(0, 0, 2, 1)], [item(0, 0, 1, 1), item(0, 1, 1, 1)]), {})
        self.assertEqual(align([item(0, 0, 1, 1)], [item(0, 0, 1, 1), item(0, 0, 1, 1)]), {})

    def test_partial_observation_blocks_overlapping_match(self):
        partial = {'row': 0, 'col': 1, 'width': None, 'height': None,
                   'outline_confirmed': False, 'visible_cells': [[0, 1]]}
        self.assertEqual(align([item(0, 0, 2, 1), partial], [item(0, 0, 2, 1)]), {})

    def test_quantile_selects_a_joint_scenario_with_stable_ties(self):
        self.assertEqual(quantile_index(np.array([100, 50, 50]), np.array([1., 1., 1.]), .1), 1)
        self.assertEqual(quantile_index(np.array([100, 50, 50]), np.array([1., 1., 1.]), .9), 0)


if __name__ == '__main__':
    unittest.main()
