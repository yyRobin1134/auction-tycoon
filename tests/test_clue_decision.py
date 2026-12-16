from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.clue_decision import (FACT_KEYS, inputs, parse, load_policy, recommend,
                                           record_recommendation, advantage)
from auction_tycoon.strategy import Clue, Limits
from auction_tycoon.clue_decision import select_guarded
from tools.train_clue_decision import compensation, episode


class DecisionModelTests(unittest.TestCase):
    def setUp(self):
        self.avg = Clue(0, '所有藏品占格每格的均价为', 6000, (0,0))
        self.other = Clue(1, '随机显示4件藏品的轮廓和品类', 6000, (0,0))
        self.cards = (self.avg, self.other)
        self.plan = SimpleNamespace(chosen=self.avg, priorities={c.text:4 for c in self.cards},
                                    price_limits={c.text:12000 for c in self.cards},voi_evals={})

    def test_mask_hidden_prices_and_padding(self):
        def observe(n, value, known=False):
            mask = np.zeros((1,len(FACT_KEYS)),bool)
            mask[0,-1] = known
            return inputs(parse(self.avg.text),np.zeros((1,n,4)),mask,np.zeros((1,6),bool),
                          3,'buy',np.array([15000]),6000,np.full(len(FACT_KEYS),value))
        x, valid = observe(5,2000)
        np.testing.assert_array_equal(x, observe(50,999999)[0])
        self.assertTrue(valid[0])
        self.assertFalse(observe(4,2000,True)[1][0])
        self.assertEqual(len(load_policy()['weights']),x.shape[1])
        self.assertEqual(advantage(load_policy(),x,6000,0)[0],0)

    def test_shadow_and_limits(self):
        def result(remaining):
            return recommend(self.cards,(),(),1,'buy',remaining,100000,self.plan,self.cards)
        self.assertEqual(result(100000)['slot'],0)
        self.assertEqual(result(100000)['guarded_slot'],0)
        self.assertIsNone(result(5999)['slot'])
        self.plan.price_limits[self.avg.text] = 0
        self.assertNotEqual(result(100000)['slot'],0)
        self.assertIs(self.plan.chosen,self.avg)
        self.assertIsNone(parse('本场藏品的最高品质为'))
        with patch('auction_tycoon.clue_decision.load_policy',side_effect=OSError):
            self.assertIsNone(record_recommendation(self.cards,(),(),1,'buy',100000,
                                                    100000,self.plan,self.cards))

    def test_compensation_is_truncated_and_never_negative(self):
        np.testing.assert_array_equal(compensation(4253650, np.array([5512000, 4100000])),
                                      [314587, 0])

    def test_horizons_do_not_discount_actions_not_yet_offered(self):
        title = self.avg.text
        card = (title,6000,parse(title))
        row = dict(rounds=4,budget=6000,items=[dict(row=0,col=0,grade='S',category='音像文件',
                   width=1,height=1,price=250000)],actual=250000,
                   menu={(2,'buy'):[card],(4,'clue'):[card]}, public={},
                   resolved={(4,title,6000):False})
        def terminal(r,visible,closed,facts,spend,evaluator,rivals):
            return (facts.sum(1)*closed.sum(1))[:,None]
        with patch('tools.train_clue_decision.finish',side_effect=terminal):
            _,samples = episode(row,Counter(),None,8,1,'skip',True,
                                horizons={(2,False):3,(4,True):1})
        np.testing.assert_allclose(samples[0][1],2.25)
        np.testing.assert_allclose(samples[1][1],3)

    def test_paired_branches_share_draws_and_no_charge_on_loss(self):
        title = self.avg.text
        card = (title,6000,parse(title))
        row = dict(rounds=2,budget=6000,items=[dict(row=0,col=0,grade='S',category='音像文件',
                   width=1,height=1,price=250000)],actual=250000,menu={(1,'clue'):[card,card]},
                   public={},resolved={(1,title,6000):False})
        def terminal(r,visible,closed,facts,spend,evaluator,rivals):
            return np.column_stack((facts.sum(1),spend,visible[:,:,0].sum(1)))
        with patch('tools.train_clue_decision.finish',side_effect=terminal):
            a,samples = episode(row,Counter(),None,8,1,None,True)
        self.assertFalse(a[:,:2].any())
        self.assertEqual(len(samples),2)
        np.testing.assert_array_equal(samples[0][1],samples[1][1])
        np.testing.assert_array_equal(samples[0][1],np.tile([1,6000,0],(8,1)))

    def test_guarded_override_preserves_limits_and_critical_clues(self):
        self.assertFalse(Limits().learned_clues)
        old = Clue(0,'随机显示5件藏品的品质',6000,(0,0))
        new = Clue(1,'随机显示3件藏品的完整信息',6000,(0,0))
        cards = (old,new)
        plan = SimpleNamespace(chosen=old,priorities={c.text:3 for c in cards},
                               price_limits={c.text:12000 for c in cards},
                               voi_evals={c.slot:SimpleNamespace(supported=True,kind='reveal',
                                          net_value=2000) for c in cards})
        def compare():
            with patch('auction_tycoon.clue_decision.advantage',
                       side_effect=[np.array([0.]),np.array([90.])]):
                return recommend(cards,(),(),1,'buy',100000,100000,plan,cards)
        result = compare()
        self.assertEqual(select_guarded(old,cards,result,True),new)
        self.assertEqual(select_guarded(old,cards,result,False),old)
        self.assertEqual(select_guarded(old,(old,),result,True),old)
        self.assertIsNone(select_guarded(None,cards,result,True))
        for kind in ('all_per_cell','grade_Z_count','grade_Z_cells'):
            plan.voi_evals[0].kind = kind
            self.assertEqual(compare()['guarded_slot'],0)
        plan.voi_evals[0].kind = 'reveal'
        plan.price_limits[new.text] = 5000
        self.assertEqual(compare()['guarded_slot'],0)
