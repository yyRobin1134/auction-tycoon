import unittest

from tools.audit_terminal_target import estimate, metrics


class TestTerminalTarget(unittest.TestCase):
    def test_rival_guard(self):
        inputs = dict(visible_cells=90, observed_quote=150, game_display_range=[80, 250])
        self.assertEqual(estimate(100, inputs), 150)
        for change in [dict(visible_cells=89), dict(observed_quote=110), dict(observed_quote=201),
                       dict(game_display_range=None), dict(game_display_range=[80, 149]),
                       dict(observed_quote=None), dict(game_display_range=[101, 180])]:
            self.assertEqual(estimate(100, inputs | change), 100)

    def test_inclusive_target(self):
        result = metrics([dict(actual=100, aa43=89, aa48=110)])
        self.assertEqual(result['aa48']['within_10'], 1)
        self.assertEqual(result['aa43']['within_10'], 0)
        self.assertEqual(result['better'], 1)
