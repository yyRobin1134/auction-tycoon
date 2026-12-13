import unittest
from unittest.mock import patch

import numpy as np

from auction_tycoon.synthetic_shadow import shadow, observed
from tools.auction_boxes import Generator, validate_layout
from tools.auction_skills import (YE, KAFKA, NICOLE, REMI, MIYABI, VIVIAN, WAN,
                                  ELLEN, PEI, SETH, YU, FIONI, FULL, SHAPE,
                                  start_round, simulate, COLLECT)
from tools.auction_arena import _simulate, _scenario, _RIVALS, BASELINE


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(10)
        self.truth = np.array([[[1,1,1,10000],[2,2,1,20000],[3,3,1,30000],[4,4,1,40000],
                                [4,5,6,300000],[5,5,6,500000],[5,5,6,800000],[2,6,1,10000]]])
        self.seen = np.zeros((1,4,8),dtype=np.uint8)
        self.full = np.zeros((1,4,6),bool)
        self.counts = np.full((1,4,2),-1)
        self.order = np.tile(np.arange(1,7),(1,4,1))

    def apply(self, roles, r):
        start_round(self.truth,np.array([roles]),self.seen,self.full,self.order,self.counts,r,self.rng)

    def test_truncated_skills(self):
        roles = [YE,MIYABI,REMI,NICOLE]
        for r in [1,2]:
            self.apply(roles,r)
        np.testing.assert_array_equal(self.seen[0,:,:2],[[7,7],[5,5],[0,0],[3,3]])
        self.assertEqual(self.full.sum(),2)
        self.apply(roles,3)
        self.assertEqual(self.full.sum(),3)
        self.assertFalse(self.seen[0,2].any())
        self.apply(roles,4)
        self.assertTrue((self.seen[0,2]==1).all())
        self.assertEqual(self.seen[0,3,0],7)
        self.assertEqual(self.seen[0,3,2],0)

    def test_private_counts_and_derived_reveals(self):
        roles = [KAFKA,YU,ELLEN,VIVIAN]
        self.apply(roles,1)
        np.testing.assert_array_equal(self.counts[0],[[2,-1],[-1,-1],[-1,3],[-1,-1]])
        self.assertEqual(self.seen[0,1,3],SHAPE)
        self.assertFalse(self.seen[0,2].any())
        for r in [2,3,4]:
            self.apply(roles,r)
        self.assertTrue(self.full[0,2,COLLECT-1])
        self.assertEqual((self.seen[0,2]==FULL).sum(),1)
        self.assertFalse(self.seen[0,3].any())

    def test_costs_and_visibility(self):
        roles = np.array([[WAN,PEI,FIONI,SETH]])
        v,_,_,fees = simulate(self.truth,roles,np.array([1]),self.rng)
        self.assertTrue(((v==0)|(v==self.truth[:,None])).all())
        self.assertEqual(fees[0,1]%12000,106000%12000)
        self.assertEqual(fees[0,2]%12000,112000%12000)
        with self.assertRaises(ValueError):
            simulate(self.truth,roles,np.array([4]),self.rng,free_schedule=(2,2,0,0))

    def test_snipe_and_compensation(self):
        costs = np.array([[106000,250000,100000,100000]])
        net,won,price,bids = _simulate(np.array([400000]),np.zeros((1,4)),costs,BASELINE,
                                       _scenario(1,2,_RIVALS),np.array([1]))
        self.assertFalse(won[0])
        self.assertEqual(price[0],600000)
        self.assertEqual(bids[0,1],1)
        self.assertEqual(net[0],6500)

    def test_layout_and_reproducibility(self):
        j = dict(grade='A',category='战术装备',width=2,height=1,row=0,col=0,price=1100000)
        with self.assertRaises(ValueError):
            validate_layout([j,j])
        with self.assertRaises(ValueError):
            validate_layout([dict(j,col=11)])
        record = dict(items=[j],actual=j['price'],board=[dict(j,cells=2)],cost=106000)
        gen = Generator([record])
        a,b = (gen.generate(8,9) for _ in range(2))
        np.testing.assert_array_equal(a.views,b.views)
        np.testing.assert_array_equal(a.values,np.full(8,1100000))
        self.assertEqual(a.costs.shape,(8,4))
        self.assertFalse(a.views[:,:,5].any())

    def test_shadow_and_missing_model(self):
        board = [dict(grade='S',category='战术装备',cells=4)]
        # A hidden settlement price must never become an exact visible price.
        np.testing.assert_array_equal(observed(board),observed([dict(board[0],price=5000000)]))
        result = shadow(board,[],5000000)
        self.assertIn('aa58_sim',result)
        self.assertLess(abs(result['aa58']/5000000-1),.055)
        with patch('auction_tycoon.synthetic_shadow._model',side_effect=OSError):
            self.assertEqual(shadow(board,[],5000000),{})
        self.assertEqual(shadow(board,[],0),{})
