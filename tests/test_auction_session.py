import unittest
from auction_tycoon.session import AuctionSession
from auction_tycoon.screen import Text


class TestSession(unittest.TestCase):
    def test_timeout_reconnect_preserves_settlement(self):
        s = AuctionSession(0, True, last_action='settled')
        page = [Text('服务器连接超时，是否继续尝试连接？',960,525),
                Text('重新登录',830,630), Text('继续连接',1130,630)]
        for bad in (page[:2],page[1:],page+[page[-1]],page+[Text('充值',810,600)]):
            self.assertIsNone(s._action(bad,'unknown'))
        for t in (0,10,20):
            self.assertIsNone(s.observe(page,'unknown',t))
            self.assertEqual(s.observe(page,'unknown',t+1),('继续连接',(1130,630)))
            s.clicked('继续连接',t+1)
            self.assertIsNone(s.observe(page,'unknown',t+3))
            self.assertIsNone(s.observe(page,'unknown',t+4))
        for t in (40,41):
            self.assertIsNone(s.observe(page,'unknown',t))
        self.assertEqual(s._action([Text('下一步',960,882)],'settlement'),('下一步',(960,882)))

    def test_stuck_settlement_bounded_retries(self):
        s = AuctionSession(0, True, last_action='settled')
        page = [Text('下一步', 960, 882)]
        for now in (1, 6, 11):
            self.assertIsNone(s.observe(page, 'settlement', now))
            self.assertEqual(s.observe(page, 'settlement', now + 1), ('下一步', (960, 882)))
            s.clicked('下一步', now + 1)
            self.assertIsNone(s.observe(page, 'settlement', now + 2))
            self.assertIsNone(s.observe(page, 'settlement', now + 3))
        for now in (17, 18, 60, 121):
            self.assertIsNone(s.observe(page, 'settlement', now))

    def test_retry_guards_and_last_win_return(self):
        s = AuctionSession(1, True, playing=True)
        s.finish(won=True)
        pages = [('settlement', [Text('下一步', 960, 882)], '下一步'),
                 ('unknown', [Text('研究站 未选择的物品转化为竞拍硬币', 900, 210),
                              Text('前往仓库', 742, 909), Text('下一步', 1192, 909)], '转换'),
                 ('unknown', [Text('获得', 674, 307), Text('竞拍硬币', 675, 618),
                              Text('确认', 699, 774)], '确认硬币到账')]
        for i, (phase, page, name) in enumerate(pages):
            now = 20 * i
            self.assertIsNone(s.observe(page, phase, now))
            self.assertEqual(s.observe(page, phase, now + 1)[0], name)
            s.clicked(name, now + 1)
            moved = page[:-1] + [Text(page[-1].value, page[-1].point[0] + 50, page[-1].point[1])]
            for t in (6, 7):
                self.assertIsNone(s.observe(moved, phase, now + t))
            self.assertFalse(s.returned_to_lobby(page, phase))
            self.assertIsNone(s.observe(page, phase, now + 8))
            self.assertEqual(s.observe(page, phase, now + 9)[0], name)
            s.clicked(name, now + 9)
        lobby = [Text('富豪场', 900, 200), Text('匹配', 1500, 900)]
        self.assertTrue(s.returned_to_lobby(lobby, 'unknown'))
        self.assertFalse(s.returned_to_lobby(lobby + page, 'unknown'))
        self.assertIsNone(s.observe(lobby, 'unknown', 55))
        self.assertIsNone(s.observe(lobby, 'unknown', 56))

    def test_continuous_does_not_finish_at_99_or_after_win(self):
        session = AuctionSession(0, True)
        self.assertEqual(session.timeout, -1)
        self.assertEqual(session.target_label, '∞')
        for _ in range(101):
            session.playing = True
            self.assertTrue(session.finish(won=True))
            self.assertFalse(session.finishing)
            page = [Text('下一步', 960, 882)]
            self.assertIsNone(session.observe(page, 'settlement'))
            self.assertEqual(session.observe(page, 'settlement')[0], '下一步')
        self.assertEqual(session.completed, 101)
        self.assertEqual(AuctionSession(1).timeout, 420)
        self.assertEqual(AuctionSession(99, True).timeout, 53460)

    def test_expired_item_requires_specific_message_and_unique_button(self):
        from auction_tycoon.session import expired_bid_button
        msg = Text('该竞拍条目已结束，无法继续出价', 963, 525)
        ok = Text('确定', 982, 628)
        self.assertEqual(expired_bid_button([msg, ok]), ok.point)
        self.assertIsNone(expired_bid_button([ok]))
        self.assertIsNone(expired_bid_button([msg, ok, ok]))
        self.assertIsNone(expired_bid_button([msg, Text('确认', 1600, 920)]))

    def test_three_games(self):
        s = AuctionSession(3)
        lobby = [Text('富豪场', 1200, 300), Text('开始拍卖', 1600, 930)]
        result = [Text('下一步', 960, 882)]
        for n in range(3):
            self.assertIsNone(s.observe(lobby, 'unknown'))
            name, point = s.observe(lobby, 'unknown')
            self.assertEqual((name, point), ('开始', (1600, 930)))
            s.last_action = name
            self.assertIsNone(s.observe(lobby, 'unknown'))
            s.playing = True
            self.assertEqual(s.finish(), n < 2)
            self.assertFalse(s.finish())
            self.assertEqual(s.completed, n + 1)
            self.assertIsNone(s.observe(result, 'settlement'))
            action = s.observe(result, 'settlement')
            if n < 2:
                self.assertEqual(action[0], '下一步')
                s.last_action = action[0]
            else:
                self.assertIsNone(action)

    def test_conversion_opt_in(self):
        words = [Text('藏品转换', 500, 300), Text('确认', 1100, 800)]
        for enabled in (True, False):
            session = AuctionSession(2, enabled, last_action='下一步')
            session.observe(words, 'unknown')
            self.assertEqual(bool(session.observe(words, 'unknown')), enabled)

    def test_other_modes_and_duplicate_controls(self):
        s = AuctionSession(5)
        start = Text('开始游戏', 1500, 900)
        rich = Text('富豪场', 1300, 400)
        for rows in ([start], [rich, start, start], [rich, start, Text('余额不足', 800, 200)],
                     [rich, start, Text('入场费50,000', 600, 640)]):
            for _ in range(2):
                self.assertIsNone(s.observe(rows, 'unknown'))
        rows = [rich, start, Text('大众场', 500, 400)]
        s.observe(rows, 'unknown')
        self.assertEqual(s.observe(rows, 'unknown')[0], '选择富豪场')

    def test_match_then_ready(self):
        for label in ('匹配', '开始匹配'):
            s = AuctionSession(30)
            for words, expected in [
                ([Text('富豪场', 450, 320), Text(label, 1590, 940)], '匹配'),
                ([Text('准 备', 960, 720)], '准备'),
            ]:
                self.assertIsNone(s.observe(words, 'unknown'))
                s.last_action, point = s.observe(words, 'unknown')
                self.assertEqual(s.last_action, expected)
                self.assertEqual(point, words[-1].point)
                self.assertIsNone(s.observe(words, 'unknown'))

    def test_ready_guards(self):
        s = AuctionSession(2)
        ready = Text('准备', 970, 700)
        for _ in range(2):
            self.assertIsNone(s.observe([ready], 'unknown'))
        s.last_action = '匹配'
        for label in ('已准备', '取消准备', '取消匹配', '匹配中', '余额不足', '大众场'):
            for _ in range(2):
                self.assertIsNone(s.observe([ready, Text(label, 800, 200)], 'unknown'))
        for _ in range(2):
            self.assertIsNone(s.observe([ready], 'final'))

class TestSettlementSkip(unittest.TestCase):
    def test_skip_once_and_drop_partial_comparison(self):
        from auction_tycoon.app import AuctionApp
        from types import SimpleNamespace
        clicks = []
        app = SimpleNamespace(limits=SimpleNamespace(auto_actions=False),
                              settlement_skip_clicked=False, settlement_stable_sig=(47250,),
                              click=lambda pt, ts: clicks.append(pt) or True)
        skip = AuctionApp._skip_settlement_reveal
        self.assertFalse(skip(app, 1))
        self.assertEqual(clicks, [])
        app.limits.auto_actions = True
        self.assertTrue(skip(app, 2))
        self.assertIsNone(app.settlement_stable_sig)
        self.assertFalse(skip(app, 3))
        self.assertEqual(clicks, [(600, 240)])

    def test_rejected_click_allows_fresh_frame(self):
        from auction_tycoon.app import AuctionApp
        from types import SimpleNamespace
        app = SimpleNamespace(limits=SimpleNamespace(auto_actions=True),
                              settlement_skip_clicked=False, click=lambda pt, ts: False)
        self.assertFalse(AuctionApp._skip_settlement_reveal(app, 1))
        self.assertFalse(app.settlement_skip_clicked)

class TestRejectedMatch(unittest.TestCase):
    def setUp(self):
        self.s = AuctionSession(30, completed=1)
        self.s.clicked('准备', 0)

    def frames(self, labels, now):
        words = [Text(label, 1100, 750) for label in labels]
        self.s.observe(words, 'unknown', now)
        action = self.s.observe(words, 'unknown', now + .35)
        if action:
            self.s.clicked(action[0], now + .35)
            return action[0]

    def test_back_to_lobby(self):
        lobby = ['富豪场', '大众场', '匹配']
        self.assertIsNone(self.frames(lobby, 1))
        self.assertEqual(self.frames(lobby, 5), '选择富豪场')
        self.assertEqual(self.frames(lobby, 7), '匹配')
        self.assertIsNone(self.frames(lobby, 9))
        self.assertEqual(self.frames(['准备', '拒绝'], 11), '准备')
        self.assertEqual(self.s.completed, 1)

    def test_requeued(self):
        self.assertIsNone(self.frames(['匹配中', '取消匹配'], 1))
        self.assertEqual(self.frames(['准备'], 3), '准备')
        self.assertIsNone(self.frames(['准备'], 4))
        self.assertIsNone(self.frames(['取消准备', '准备'], 12))
        self.assertEqual(self.frames(['准备'], 14), '准备')

    def test_popup(self):
        self.assertIsNone(self.frames(['确定'], 7))
        self.assertEqual(self.frames(['有玩家拒绝了匹配', '确定'], 9), '关闭匹配提示')
        self.assertEqual(self.frames(['富豪场', '匹配'], 11), '匹配')
        self.assertEqual(self.frames(['匹配失败', '重新匹配'], 13), '重新匹配')
        self.assertEqual(self.frames(['准备'], 16), '准备')
        self.assertEqual(self.s.completed, 1)

class TestResearchPage(unittest.TestCase):
    def test_compact_pair_when_full_screen_ocr_misses_next(self):
        import numpy as np
        from auction_tycoon.session import read_research_next
        words = [Text('未选择的物品也转化为竞拍硬币', 1202, 396),
                 Text('放入研究站仓库', 680, 458), Text('前往仓库', 826, 905),
                 Text('拍卖循环：下一步', 174, 901)]
        image = np.zeros((1080, 1920), dtype=np.uint8)
        image[905, 1131] = 1
        read_research_next(words, image, lambda roi, threshold: '下一步' if roi.any() else '')
        s = AuctionSession(99, True, 6, last_action='下一步')
        self.assertIsNone(s.observe(words, 'unknown'))
        action, (x, y) = s.observe(words, 'unknown')
        self.assertEqual(action, '转换')
        self.assertLess(abs(x - 1131), 25)
        self.assertEqual(y, 905)
        self.assertEqual(s.completed, 6)

    def test_research_next_requires_verified_label_and_opt_in(self):
        import numpy as np
        from auction_tycoon.session import read_research_next
        words = [Text('未选择的物品也转化为竞拍硬币', 1294, 220),
                 Text('选择物品，放入研究站仓库', 452, 305), Text('前往仓库', 742, 909)]
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        read_research_next(words, image, lambda *a, **kw: '前往仓库')
        self.assertEqual(len(words), 3)
        read_research_next(words, image, lambda *a, **kw: '下一步')
        for enabled in (False, True):
            s = AuctionSession(30, enabled, 7, last_action='下一步')
            self.assertIsNone(s.observe(words, 'unknown'))
            self.assertEqual(s.observe(words, 'unknown'), ('转换', (1192, 909)) if enabled else None)
            s.clicked('转换', 1)
            self.assertIsNone(s.observe(words, 'unknown', 10))
            self.assertEqual(s.completed, 7)

class TestCoinReward(unittest.TestCase):
    def test_daily_reward_during_lobby(self):
        words = [Text('获得', 960, 422), Text('300000', 960, 598),
                 Text('竞拍硬币', 960, 626), Text('确认', 977, 730)]
        for origin in ('选择富豪场', '匹配', '准备'):
            s = AuctionSession(0, True, 140, last_action=origin)
            for frame in (words[:1] + words[2:], words + [Text('购买', 800, 400)]):
                for _ in range(2):
                    self.assertIsNone(s.observe(frame, 'unknown'))
            self.assertIsNone(s.observe(words, 'unknown'))
            self.assertEqual(s.observe(words, 'unknown'), ('确认硬币到账', (977, 730)))
            s.clicked('确认硬币到账', 1)
            self.assertEqual(s.completed, 140)

    def test_reward_then_lobby(self):
        words = [Text('获得', 674, 307), Text('2689150', 674, 575),
                 Text('竞拍硬币', 675, 618), Text('确认', 699, 774)]
        s = AuctionSession(30, True, 3, last_action='转换')
        for frame in (words[1:], words[:-1], words + [Text('确定', 950, 770)]):
            for _ in range(2):
                self.assertIsNone(s.observe(frame, 'unknown'))
        self.assertIsNone(s.observe(words, 'unknown'))
        self.assertEqual(s.observe(words, 'unknown'), ('确认硬币到账', (699, 774)))
        s.clicked('确认硬币到账', 1)
        self.assertIsNone(s.observe(words, 'unknown'))
        lobby = [Text('富豪场', 960, 300), Text('匹配', 1500, 850)]
        s.observe(lobby, 'unknown')
        self.assertEqual(s.observe(lobby, 'unknown')[0], '匹配')
        self.assertEqual(s.completed, 3)

class TestIssue2(unittest.TestCase):
    def test_room_mismatch_after_ready(self):
        session = AuctionSession(99, True, 7, last_action='准备')
        words = [Text('房间出现问题，双端不一致', 960, 445), Text('确定', 980, 580)]
        self.assertIsNone(session.observe(words, 'unknown'))
        self.assertEqual(session.observe(words, 'unknown'), ('关闭客户端提示', (980, 580)))

    def test_client_mismatch_recovers_without_spending_game(self):
        s = AuctionSession(30, completed=7, last_action='准备')
        for text in ('客户端不一致', '客户端版本不一致'):
            words = [Text(text, 950, 420), Text('确认', 955, 690)]
            self.assertIsNone(s.observe(words, 'unknown'))
            action = s.observe(words, 'unknown')
            self.assertEqual(action, ('关闭客户端提示', (955, 690)))
            s.clicked(action[0], 1)
            self.assertIsNone(s.observe(words, 'unknown'))
            lobby = [Text('富豪场', 900, 200), Text('匹配', 1520, 820)]
            s.observe(lobby, 'unknown')
            s.clicked(s.observe(lobby, 'unknown')[0], 3)
        self.assertEqual((s.completed, s.mismatch_count), (7, 2))
        for text in ('客户端不一致，请重启', '客户端不一致，需要更新', '确认购买'):
            words = [Text(text, 950, 420), Text('确认', 955, 690)]
            for _ in range(2):
                self.assertIsNone(s.observe(words, 'unknown'))

    def test_last_win_conversion_never_starts_another_game(self):
        for count in (1, 30):
            s = AuctionSession(count, True, count - 1, playing=True)
            self.assertTrue(s.finish(won=True))
            self.assertTrue(s.finishing)
            for phase, words, name in [
                ('settlement', [Text('下一步', 960, 880)], '下一步'),
                ('unknown', [Text('研究站 未选择的物品转化为竞拍硬币', 900, 210),
                             Text('前往仓库', 742, 909), Text('下一步', 1192, 909)], '转换'),
                ('unknown', [Text('获得', 674, 307), Text('竞拍硬币', 675, 618),
                             Text('确认', 699, 774)], '确认硬币到账')]:
                self.assertIsNone(s.observe(words, phase))
                self.assertEqual(s.observe(words, phase)[0], name)
                s.clicked(name, 1)
            for _ in range(2):
                self.assertIsNone(s.observe([Text('富豪场', 900, 200), Text('匹配', 1500, 900)], 'unknown'))
            self.assertEqual(s.completed, count)
        self.assertFalse(AuctionSession(1, False, playing=True).finish(won=True))
        self.assertFalse(AuctionSession(1, True, playing=True).finish(won=False))
