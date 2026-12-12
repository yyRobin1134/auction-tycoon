import unittest

from tools.audit_clue_learning import evaluate, link_candidate
from tools.data_paths import default_data_dir


def event(at, sequence=None, price=6000):
    row = {'at': at, 'phase': 'buy', 'round_no': 1, 'selected_slot': 0,
           'cards': [{'slot': 0, 'price': price, 'text': 'test card'}]}
    if sequence is not None:
        row['sequence'] = sequence
    return row


class ClueLearningAuditTest(unittest.TestCase):
    def test_explicit_and_inferred_links_require_matching_context(self):
        events = [event('10:00:01.000', 1), event('10:00:02.000', 2),
                  event('10:00:03.000', 3)]
        action = {'at': '10:00:02.500', 'phase': 'buy', 'round_no': 1,
                  'slot': 0, 'offer': 6000, 'title': 'test card'}
        self.assertEqual(link_candidate(events, action), (1, 'inferred_latest', 2))
        self.assertEqual(link_candidate(events, {**action, 'candidate_event_sequence': 1}),
                         (0, 'explicit_sequence', 1))
        self.assertEqual(link_candidate(events, {**action, 'candidate_event_sequence': 3}),
                         (None, 'broken_explicit', 1))
        self.assertEqual(link_candidate(events, {**action, 'offer': 9999}), (None, 'unmatched', 0))

    def test_local_aa46_cohort_when_available(self):
        data = default_data_dir()
        cohort = data / 'review' / 'aa38_engine_comparison_20261212.csv'
        if not cohort.exists():
            self.skipTest('local AA38 cohort unavailable')
        report = evaluate(data, cohort)
        c = report['counts']
        for key, expected in {'history_matches': 91, 'history_events': 3507,
                              'new_matches': 8, 'new_events': 303, 'new_actions': 54,
                              'link_explicit_sequence': 39, 'link_inferred_latest': 15,
                              'settlement_charge_total_new': 268000, 'windows': 130,
                              'frames': 668, 'comparable_windows': 104,
                              'pulse_candidate_windows': 5,
                              'stable_footprint_candidate_windows': 4}.items():
            self.assertEqual(c[key], expected, key)
        self.assertTrue(all(a['reveal_target'] is None for a in report['actions']))
        self.assertTrue(all(w['manual_label'] is None and w['target_comparison'] is None
                            for w in report['flash_windows']))
        self.assertEqual(report['opening_z']['history']['n'], 74)
        self.assertAlmostEqual(report['opening_z']['history']['model_brier'], 0.2356, places=4)
        self.assertEqual(report['opening_z']['new']['n'], 7)
        self.assertAlmostEqual(report['opening_z']['new']['model_brier'], 0.1515, places=4)


if __name__ == '__main__':
    unittest.main()
