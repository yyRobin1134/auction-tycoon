import unittest
import numpy as np
from tools.early_trigger import branch
from tools.auction_skills import YE, FIONI, simulate
from tools.auction_arena import settle
from unittest.mock import patch
from tools.auction_skills import start_round

class TriggerTests(unittest.TestCase):
    def setUp(self):
        self.items=[{'grade':'Z','category':'音像文件','width':1,'height':1,'price':4000000} for _ in range(5)]
        self.roles=np.array([[YE,FIONI,YE,YE]]*12)
    def test_deterministic_and_fee(self):
        a=branch(self.items,self.roles,2,True,42); b=branch(self.items,self.roles,2,True,42)
        for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
        self.assertTrue((a[1][:,0]>=250000).all())
        self.assertTrue((a[3]==0).all())
    def test_no_trigger_fee_on_wait(self):
        a=branch(self.items,self.roles,4,False,42)
        self.assertTrue((a[3]==-1).all())
    def test_predecision_excludes_bonus_and_hidden_prices(self):
        before, alternate = [], []
        branch(self.items,self.roles,2,True,42,before)
        with patch('tools.auction_skills.DECK', np.array([[1,1,3]]*12)):
            left, right = [], []
            branch(self.items,self.roles,2,True,42,left)
            branch([dict(i,price=5) for i in self.items],self.roles,2,True,42,right)
            np.testing.assert_array_equal(left, right)
        branch(self.items,self.roles,2,True,42,alternate)
        self.assertEqual(len(before),1)
        np.testing.assert_array_equal(before,alternate)
    def test_loser_compensation(self):
        np.testing.assert_array_equal(settle(np.array([100]),np.array([200]),np.array([10]),np.array([False]),np.array([20])),np.array([20]))
    def test_fioni_bonus(self):
        truth=np.tile(np.array([[5,6,1,4000000]]*40)[None,:,:],(100,1,1))
        roles=np.full((100,4),YE); roles[:,0]=FIONI
        early=simulate(truth,roles,np.full(100,2),np.random.default_rng(4),snipers=np.zeros(100,dtype=int))[0]
        baseline=simulate(truth,roles,np.full(100,2),np.random.default_rng(4),snipers=np.full(100,-1))[0]
        self.assertGreater((early[:,0]!=baseline[:,0]).sum(),0)
        np.testing.assert_array_equal(early[:,1:],baseline[:,1:])

class RoundBoundaryTests(unittest.TestCase):
    def test_initiator_only_receives_one_or_three_clues(self):
        truth = np.tile(np.array([[5,6,1,4000000]]*5)[None,:,:], (2,1,1))
        roles = np.array([[YE, YE, YE, YE], [FIONI, YE, YE, YE]])
        # Distinct full-price reveals mark the three bonus draws. Earlier
        # purchases and public draws contribute nothing in this controlled deck.
        def draw(rng, ids, slots):
            result = np.zeros(ids.shape+(slots,), dtype=np.uint8)
            if draw.remaining:
                draw.remaining -= 1
                result[..., draw.remaining] = 15
            return result
        draw.remaining = 0
        def start_bonus(*args):
            draw.remaining = 3
        with patch('tools.auction_skills.clue', side_effect=draw):
            state, _, _, _ = simulate(truth, roles, np.full(2,2), np.random.default_rng(2),
                                      snipers=np.zeros(2,dtype=int), trigger_after_buy=True,
                                      before_bonus=start_bonus)
        np.testing.assert_array_equal((state[:,:,:,3]>0).sum(2), [[1,0,0,0],[3,0,0,0]])

    def test_early_stops_before_next_round(self):
        truth=np.tile(np.array([[5,6,1,4000000]]*5)[None,:,:],(2,1,1))
        roles=np.full((2,4),YE)
        with patch('tools.auction_skills.start_round', wraps=start_round) as wrapped:
            simulate(truth, roles, np.full(2,2), np.random.default_rng(2), snipers=np.zeros(2,dtype=int))
        self.assertEqual([call.args[6] for call in wrapped.call_args_list], [1,2])
