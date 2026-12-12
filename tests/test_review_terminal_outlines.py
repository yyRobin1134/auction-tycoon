import unittest

from tools.review_terminal_outlines import replay_geometry


def item(col, width, grade='C', category=None, **kw):
    out = {'row': 0, 'col': col, 'width': width, 'height': 1, 'cells': width,
           'visible_cells': [[0, c] for c in range(col, col + width)],
           'outline_confirmed': True, 'grade': grade, 'category': category,
           'exact_price': None, 'revealed': False, 'highest_quality': False, 'highest_value': False}
    out.update(kw)
    return out


CATALOG = [{'width': w, 'height': 1, 'grade': g, 'category': c, 'price': p}
           for w in (1, 2) for g in ('C', 'A') for c in ('one', 'two') for p in (100, 200)]


def frames(left=None, right=None, target=None):
    left, right = left or item(0, 1), right or item(1, 1)
    target = target or item(0, 2)
    return [{'hud_origin_sequence': n, 'board': [left.copy(), right.copy()]} for n in (1, 2, 3)] + [
        {'hud_origin_sequence': 4, 'board': [target]}]


class OutlineReplayTests(unittest.TestCase):
    def test_unique_cover_and_preserves_evidence(self):
        fs = frames(item(0, 1, category='one', exact_price=100, revealed=True), item(1, 1, category='two'))
        board, decisions = replay_geometry(fs, CATALOG)
        self.assertEqual(decisions[-1]['status'], 'replaced')
        self.assertEqual(board[0]['exact_price'], 100)
        self.assertTrue(board[0]['revealed'])
        self.assertEqual(board[1]['category'], 'two')
        self.assertEqual(fs[-1]['board'][0]['width'], 2)

    def test_rejects_unassigned_new_evidence(self):
        board, decisions = replay_geometry(frames(target=item(0, 2, category='one')), CATALOG)
        self.assertEqual(decisions[-1]['status'], 'final_attribute_unassigned')
        self.assertEqual(len(board), 1)

    def test_rejects_overlapping_partial(self):
        fs = frames()
        fs[-1]['board'].append({'visible_cells': [[0, 1]], 'outline_confirmed': False})
        board, decisions = replay_geometry(fs, CATALOG)
        self.assertEqual(decisions[-1]['status'], 'overlap')
        self.assertEqual(len(board), 2)

    def test_catalog_and_conflicting_history_fail_closed(self):
        fs = frames(item(0, 1, category='missing'))
        self.assertEqual(replay_geometry(fs, CATALOG)[1][-1]['status'], 'catalog_incompatible')
        fs = frames()
        fs[1]['board'][0]['grade'] = 'A'
        self.assertEqual(replay_geometry(fs, CATALOG)[1][-1]['status'], 'historical_attribute_conflict')

    def test_source_dedup_and_missing_source(self):
        fs = frames()
        for f in fs:
            f['hud_origin_sequence'] = 1
        self.assertEqual(replay_geometry(fs, CATALOG)[1][-1]['status'], 'replaced')
        self.assertFalse(any(d['status'] == 'replaced' for d in replay_geometry(fs, CATALOG, 'hud_origin')[1]))
        del fs[0]['hud_origin_sequence']
        self.assertEqual(replay_geometry(fs, CATALOG, 'hud_origin')[1][0]['status'], 'missing_hud_origin')

    def test_covered_region_may_expand_without_overlap(self):
        fs = frames(item(0, 2), item(2, 1), item(0, 1))
        # There is only one possible historical item covering the target.
        board, decisions = replay_geometry(fs, CATALOG)
        self.assertEqual(decisions[-1]['status'], 'replaced')
        self.assertEqual(board[0]['width'], 2)
        # A newly visible partial in the expansion area blocks replacement.
        fs[-1]['board'].append({'visible_cells': [[0, 1]], 'outline_confirmed': False})
        self.assertFalse(any(d['status'] == 'replaced' for d in replay_geometry(fs, CATALOG)[1]))

    def test_board_source_dedup_and_illegal_parent_grade(self):
        fs = frames(item(0, 1, grade='C'), item(1, 1, grade='A'), item(0, 2, grade='C'))
        catalog = [row for row in CATALOG if row['width'] == 1]
        for n, frame in enumerate(fs):
            frame['board_source_sequence'] = n
            frame['observed_outlines'] = [item['visible_cells'] for item in frame['board']]
        board, decisions = replay_geometry(fs, catalog, 'board_source')
        self.assertEqual(decisions[-1]['status'], 'replaced')
        self.assertEqual([piece['grade'] for piece in board], ['C', 'A'])
        self.assertEqual(decisions[-1]['target_evidence']['grade'], 'C')
        for frame in fs[:3]:
            frame['observed_outlines'] = []
        self.assertFalse(any(d['status'] == 'replaced' for d in replay_geometry(fs, catalog, 'board_source')[1]))
        for frame in fs:
            frame['board_source_sequence'] = 1
        self.assertFalse(any(d['status'] == 'replaced' for d in replay_geometry(fs, catalog, 'board_source')[1]))
        del fs[0]['board_source_sequence']
        self.assertEqual(replay_geometry(fs, catalog, 'board_source')[1][0]['status'], 'missing_board_source')

    def test_non_unique_cover(self):
        fs = []
        for n in range(3):
            fs.append({'board': [item(0, 1), item(1, 1), item(2, 1), item(0, 2), item(1, 2)]})
        fs.append({'board': [item(0, 3)]})
        self.assertEqual(replay_geometry(fs, CATALOG)[1][-1]['status'], 'ambiguous_cover')


if __name__ == '__main__':
    unittest.main()
