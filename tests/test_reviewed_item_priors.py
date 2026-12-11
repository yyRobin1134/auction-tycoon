from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from auction_tycoon.item_priors import count_items
from tools.evaluate_item_priors import count_inputs, evaluate, export_priors


def _item(col, price, *, ambiguous=False):
    return {'row': 0, 'col': col, 'grade': 'S', 'category': 'original', 'width': 2,
            'height': 3, 'price': price, 'ambiguous': ambiguous}


class TestReviewedPriors(unittest.TestCase):
    def test_review_changes_only_count_inputs(self):
        raw = {'a': {'blind_box_value': 1_400_000, 'items': [
            _item(0, 700_000), _item(1, 400_000), _item(2, 200_000, ambiguous=True), _item(3, 100_000),
        ]}}
        original = deepcopy(raw)
        verified = ('S', 'verified', 2, 3, 900_000)
        reviews = {('a', 0, 0): verified, ('a', 0, 1): None, ('a', 0, 2): verified,
                   ('a', 0, 3): ('S', 'different footprint', 3, 2, 190_000)}
        inputs, changes = count_inputs(raw, [], reviews)
        self.assertEqual(dict(count_items(inputs.values()).counts), {verified: 2})
        self.assertEqual(changes[-1]['reason'], 'footprint_mismatch')
        self.assertEqual(raw, original)
        output = export_priors(raw, [], reviews, {})
        self.assertEqual(output['reviewed_labels'],
                         {'replaced': 1, 'newly_verified': 1, 'excluded_from_previous_counts': 2})
        self.assertEqual(output['counts'], [[*verified, 2]])

    def test_fold_counts_exclude_held_identity_even_in_archive(self):
        raw = {'a': {'items': [_item(0, 100_000)]}, 'b': {'items': [_item(0, 200_000)]}}
        duplicate = {'name': 'a', 'items': [_item(0, 300_000)]}
        archive = {'name': 'c', 'items': [_item(0, 200_000)]}

        def estimate(case, _catalog, priors, _settlement):
            counts = priors.counts
            if counts:
                expected = ({200_000: 2} if case.name == 'a' else {100_000: 1, 200_000: 1})
                self.assertEqual({key[-1]: count for key, count in counts.items()}, expected)
            return {'name': case.name, 'actual': 10_000_000, 'actual_cells': 40, 'prediction': 9_500_000,
                    'visible_cells': 30, 'predicted_cells': 38, 'seen_z': 0, 'non_z_density': 5000}

        module = 'tools.evaluate_item_priors'
        with patch(f'{module}.load_settlements', return_value=raw), \
             patch(f'{module}.archive_settlements', return_value=[duplicate, archive]), \
             patch(f'{module}.reconciled_settlements', return_value=(raw, {'rich_tier': 2})), \
             patch(f'{module}.load_recorded_matches', return_value=(SimpleNamespace(name='a'), SimpleNamespace(name='b'))), \
             patch(f'{module}.estimate', side_effect=estimate):
            report = evaluate(Path('not-needed'), compare_reviewed=True)
        first, second = report['fold_outcomes']
        self.assertEqual((first['training_matches'], first['holdout_matches']), (['b', 'c'], ['a']))
        self.assertEqual((second['training_matches'], second['holdout_matches']), (['a', 'c'], ['b']))
        self.assertTrue(all(f['holdout_count_contribution'] == 0 for f in (first, second)))
        self.assertEqual(report['review_comparison']['after']['cohorts']['value_at_least_10m']['cases'], 2)


if __name__ == '__main__':
    unittest.main()
