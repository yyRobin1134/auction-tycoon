from collections import Counter
import unittest
import numpy as np

from tools.train_early_clues import menus, play, adjudicate, parse, CATEGORIES
from tools.audit_early_transfer import choose, candidate


class EarlyClues(unittest.TestCase):
    def setUp(self):
        self.title = '所有s级藏品的总数量为?件'
        self.other = '所有z级藏品的总数量为?件'
        self.row = dict(rounds=2, budget=10000, items=[
            dict(row=0, col=0, grade='S', category=CATEGORIES[0],
                 price=250000, width=1, height=1)])

    def event(self, turn, phase, time, highest=None):
        return dict(phase=phase, round_no=turn, at=time, cards=[
            dict(text=t,price=6000,status='available',highest=highest)
            for t in (self.title,self.other)])

    def test_time_and_budget(self):
        events = [self.event(1,'buy','23:59:55'),self.event(2,'buy','00:00:10'),
                  self.event(3,'clue','00:00:11'),self.event(2,'clue','00:01:00')]
        menu = menus(dict(clue_events=events),2,'00:00:20')
        self.assertEqual(set(menu),{(1,'buy'),(2,'buy')})
        result = play(self.row, menu, Counter(), (1,4,2), 8, 3)
        np.testing.assert_array_equal(result[4],np.ones(8))
        self.assertTrue((result[6]==6000).all())
        self.assertTrue((result[2].sum(1)==1).all())

    def test_outbid_does_not_reveal_or_charge(self):
        events = [self.event(1,'clue','12:00:01'), self.event(1,'clue','12:00:02',9000)]
        data = dict(clue_events=events)
        menu = menus(data,2,'12:00:04')
        self.row['resolved'] = adjudicate(data,menu)
        result = play(self.row,menu,Counter(),(1,4,2),16,1)
        self.assertFalse(result[2].any())
        self.assertTrue((result[4]==1).all())
        self.assertFalse(result[5].any())
        self.assertFalse(result[6].any())

    def test_grade_outline_reveals_grade(self):
        self.assertEqual(parse('显示所有z级藏品的轮廓'),('grade','Z',5))

    def test_transfer_limits_and_cutoff(self):
        y = np.full(70, 6.)
        base,masked,sim = np.full(70,5.),np.full(70,9.),np.full(70,4.)
        active = np.arange(70)%2 == 0
        weight = choose(y,base,masked,sim,active,60)
        y[60:] = 3
        self.assertEqual(choose(y,base,masked,sim,active,60),weight)
        result = candidate(base,masked,sim,active,weight)
        self.assertTrue((result[active] <= 5.5).all())
        self.assertTrue((result[~active] == 5.).all())
