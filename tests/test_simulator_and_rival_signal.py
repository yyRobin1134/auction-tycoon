from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.recorder import MatchRecorder
from auction_tycoon.screen import ClueCard, View
from auction_tycoon.settlement import SettlementSummary
from auction_tycoon.simulator import (
    SimulationParams, load_backtest_cases, load_recorded_matches, run_backtest, search_parameters,
)
from auction_tycoon.strategy import BID_STEP, STARTING_BID, Evidence, Limits
from auction_tycoon.valuation import (
    RIVAL_SIGNAL_MIN_BID, load_catalog, simulate_board_scenarios, summarize_distribution,
    summarize_scenario_distribution,
)


class TestSimulatorAndRivalSignal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog()
        cls.cases = load_backtest_cases(ROOT / 'tests' / 'fixtures' / 'backtest_cases.json')

    def test_backtest_baseline_and_compensation_and_parameter_guard(self) -> None:
        baseline = SimulationParams()
        rep_base = run_backtest(self.cases, self.catalog, baseline)
        self.assertEqual(rep_base.cases_evaluated, 15)
        self.assertGreater(rep_base.total_profit, 5_000_000)
        self.assertEqual(rep_base.unsafe_count, 0)
        self.assertLessEqual(rep_base.max_loss, 200_000)

        # 验证 焉知非福 补偿分红（client-1110 / holdout-B-751 未拍得时高于纯扣本）
        comp_cases = {r.name: r for r in rep_base.per_case}
        self.assertEqual(comp_cases['client-1110'].pnl, 98_187)
        self.assertEqual(comp_cases['holdout-B-751'].pnl, 187_312)

        # 验证调高分位会触及 latest 安全红线并被模拟器识别为 unsafe
        aggressive = SimulationParams(bid_percentile=0.30)
        reports = search_parameters(self.cases, self.catalog, (aggressive, baseline))
        self.assertEqual(reports[0].params, baseline)
        rep_agg = next(r for r in reports if r.params == aggressive)
        self.assertGreater(rep_agg.unsafe_count, 0)

    def test_rival_bid_signal_reweights_without_trap_overbid(self) -> None:
        base_rep = run_backtest(self.cases, self.catalog, SimulationParams(use_rival_signal=False))
        rival_rep = run_backtest(self.cases, self.catalog, SimulationParams(use_rival_signal=True))
        self.assertEqual(rival_rep.unsafe_count, 0)
        self.assertEqual(rival_rep.max_loss, base_rep.max_loss)
        self.assertLessEqual(rival_rep.mape, base_rep.mape)

        # 单局低于阈值不触发，高于阈值仅温和压低明显低于对手出价的情景
        partial = next(c for c in self.cases if c.name == 'client-970')
        dist = simulate_board_scenarios(partial.board, partial.facts, self.catalog)
        bv_none = summarize_distribution(dist, rival_highest=None)
        bv_low = summarize_distribution(dist, rival_highest=RIVAL_SIGNAL_MIN_BID - BID_STEP)
        bv_high = summarize_distribution(dist, rival_highest=7_100_000)
        self.assertEqual(bv_none.prediction, bv_low.prediction)
        self.assertGreaterEqual(bv_high.prediction, bv_none.prediction)

        summary = summarize_scenario_distribution(dist, rival_highest=7_100_000)
        self.assertIsNotNone(summary)
        self.assertLessEqual(summary['p10'], summary['p50'])
        self.assertLessEqual(summary['p50'], summary['p90'])

    def test_recorded_match_roundtrip_into_simulator(self) -> None:
        item = BoardItem(0, 0, 2, 2, 4, 'S', '收藏纪念', ((0, 0), (0, 1), (1, 0), (1, 1)), True, True, 500_000)
        facts = (Fact('grade', 'S', 'count', 1),)
        dist = simulate_board_scenarios((item,), facts, self.catalog)
        bv = summarize_distribution(dist)

        rec = MatchRecorder(Limits(auto_actions=True))
        card = ClueCard(0, '随机显示3件藏品的完整信息', 6_000, None, 'available')
        clue_view = View('buy', Evidence(), round_no=1, spend=12_000, purchases=0, clue_cards=(card,))
        rec.record_clue_round(clue_view, {0: '优先'}, 0, bv, facts, extra_rankings={'voi': [{'slot': 0, 'net_value': 10_000}]})
        final_view = View(
            'final', Evidence(), round_no=4, seconds=10, spend=12_000, balance=12_000_000,
            highest=5_600_000, remaining=5, leader_is_self=False,
        )
        rec.record_final_state(final_view, 5_800_000, 6_412_000, 112_000, bv, (item,), facts, scenario_dist=dist)
        rec.record_settlement(SettlementSummary(
            outcome='lost', blind_box_value=7_400_000, winner_spend=5_740_000, winner_profit=1_660_000,
            own_pnl=-112_000, rival_pnls=(), items=(), total_cells=100, grade_counts=(('S', 1),), ready=True,
        ))

        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp)
            out = rec.flush(root_dir)
            self.assertIsNotNone(out)
            loaded = load_recorded_matches(root_dir / 'matches')
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].rival_max_bid, 5_600_000)
            rep = run_backtest(loaded, self.catalog, SimulationParams(use_rival_signal=True))
            self.assertEqual(rep.cases_evaluated, 1)


if __name__ == '__main__':
    unittest.main()
