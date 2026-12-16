"""Finite or continuous auction sessions. Only act on repeated, unambiguous OCR observations."""
from dataclasses import dataclass, replace

from .screen import Text, clean


def expired_bid_button(words):
    message = ''.join(clean(w.value) for w in sorted(words, key=lambda w: w.x)
                      if 580 <= w.x <= 1340 and 470 <= w.y <= 570)
    if '竞拍条目已结束' not in message or '无法继续出价' not in message:
        return None
    buttons = [w.point for w in words if clean(w.value) in ('确定', '确认')
               and 850 <= w.x <= 1070 and 590 <= w.y <= 670]
    return buttons[0] if len(buttons) == 1 else None


def research_page(text):
    return ('研究站' in text and '竞拍硬币' in text
            and ('选择物品' in text or ('前往仓库' in text and '未选择' in text)))


def read_research_next(words, image, read_line):
    """Full-screen OCR sometimes misses the white label beside the green check."""
    text = ''.join(clean(w.value) for w in words)
    if not research_page(text) or any(clean(w.value) == '下一步' and w.x >= 960 and w.y >= 720
                                      for w in words):
        return
    anchors = [w for w in words if clean(w.value) == '前往仓库' and 600 < w.x < 900 and w.y >= 720]
    if len(anchors) != 1:
        return
    anchor = anchors[0]
    # Mirror the left label about the 1080p screen center. Icon spacing
    # shifts the text midpoint slightly right of the button pair's center.
    y = anchor.y
    mirrored = image.shape[1] - anchor.x + 20
    legacy = anchor.x + 450
    centers = (legacy,) if abs(mirrored - legacy) <= 12 else (mirrored, legacy)
    for x in centers:
        label = read_line(image[y-32:y+32, x-85:x+85], threshold=0.5)
        if clean(label or '') == '下一步':
            words.append(Text('下一步', x, y))
            return


@dataclass
class AuctionSession:
    target: int
    convert: bool = False
    completed: int = 0
    playing: bool = False
    last_action: str = ''
    candidate: tuple | None = None
    clicked_at: float | None = None
    requeued: bool = False
    finishing: bool = False
    mismatch_count: int = 0
    retry_origin: str | None = None
    retry_point: tuple[int, int] | None = None
    retries: int = 0
    reconnects: int = 0
    reconnect_at: float | None = None

    @property
    def target_label(self):
        return str(self.target) if self.target else '∞'

    @property
    def timeout(self):
        if self.target == 0:
            return -1
        return 420 * self.target + 120 * (self.target - 1 + int(self.convert))

    def clicked(self, name, now):
        if name == '继续连接':
            self.reconnects += 1
            self.reconnect_at = now
            self.candidate = None
            return  # Preserve the interrupted settlement or lobby step.
        self.reconnects = 0
        self.reconnect_at = None
        if name == '关闭客户端提示':
            self.mismatch_count += 1
        if name != self.last_action:
            self.retries = 0
            self.retry_origin = self.last_action
            self.retry_point = self.candidate[1] if self.candidate and self.candidate[0] == name else None
        else:
            self.retries += 1
        self.last_action = name
        self.clicked_at = now
        self.candidate = None
        self.requeued = False

    def finish(self, won=False):
        if not self.playing:
            return False
        self.completed += 1
        self.playing = False
        self.clicked('settled', None)
        self.mismatch_count = 0
        self.finishing = self.completed == self.target and self.convert and won
        return self.target == 0 or self.completed < self.target or self.finishing

    def returned_to_lobby(self, words, phase):
        if not self.finishing or self.last_action != '确认硬币到账':
            return False
        # Recognize the lobby without allowing the real session to start a game.
        lobby = replace(self, finishing=False, target=0)._action(words, phase)
        return bool(lobby and lobby[0] in ('匹配', '开始', '选择富豪场')
                    and not any(clean(w.value) == '获得' for w in words))

    def observe(self, words, phase, now=None):
        action = self._action(words, phase)
        if action and action[0] == '继续连接' and (self.reconnects >= 3 or (
                self.reconnect_at is not None and (now is None or now - self.reconnect_at < 8))):
            self.candidate = None
            return None
        # Re-run the original page guards on fresh OCR. A different next action
        # takes precedence. Never repeat bids or purchases through this path.
        retry = False
        if (now is not None and self.clicked_at is not None and now - self.clicked_at >= 4
                and self.retries < 2 and self.retry_origin is not None and self.retry_point
                and self.last_action in ('下一步', '确认硬币到账', '转换')
                and (not action or action[0] == self.last_action)):
            original = replace(self, last_action=self.retry_origin)._action(words, phase)
            if (original and original[0] == self.last_action
                    and (self.last_action != '转换' or (
                        research_page(''.join(clean(w.value) for w in words))
                        and any(clean(w.value) == '下一步' and w.point == original[1] for w in words)))
                    and max(abs(a - b) for a, b in zip(original[1], self.retry_point)) <= 16):
                action, retry = original, True
        previous, self.candidate = self.candidate, action
        if not action or not previous or action[0] != previous[0]:
            return None
        elapsed = now - self.clicked_at if now is not None and self.clicked_at is not None else 0
        if action[0] == self.last_action and not retry and not (
                action[0] in ('匹配', '开始', '准备', '重新匹配') and (self.requeued or elapsed >= 6)):
            return None
        if self.last_action == '准备' and action[0] in ('选择富豪场', '匹配', '开始') and elapsed < 4:
            return None
        if max(abs(a - b) for a, b in zip(action[1], previous[1])) <= 16:
            return action

    def _action(self, words, phase):
        if self.playing or (self.target != 0 and self.completed >= self.target and not self.finishing):
            return None
        rows = [(clean(w.value), w.point) for w in words]
        text = ''.join(t for t, _ in rows)
        if '服务器连接超时' in text or '继续连接' in text:
            message = ''.join(t for t,(x,y) in rows if 580 <= x <= 1340 and 460 <= y <= 570)
            buttons = [p for t,p in rows if t == '继续连接' and 990 <= p[0] <= 1260 and 590 <= p[1] <= 680]
            if ('服务器连接超时' in message and '是否继续尝试连接' in message
                    and len(buttons) == 1 and not any(k in text for k in ('购买','充值','退出游戏'))):
                return '继续连接', buttons[0]
            return None

        def button(name, labels, min_y=550, min_x=0):
            points = [p for t, p in rows if t in labels and p[1] >= min_y and p[0] >= min_x]
            if len(points) == 1:
                return name, points[0]

        if phase == 'settlement':
            if self.last_action == 'settled':
                return button('下一步', ('下一步',), 760)
            return None
        if phase != 'unknown' or any(x in text for x in ('不足', '购买', '充值', '退出游戏')):
            return None
        room_mismatch = '房间出现问题' in text and '双端不一致' in text
        if room_mismatch or ('客户端' in text and '不一致' in text):
            if self.finishing or any(x in text for x in ('重启', '退出', '更新', '重新登录')):
                return None
            ok = button('关闭客户端提示', ('确定', '确认', '知道了', '关闭'), 400)
            if ok and 500 <= ok[1][0] <= 1420 and ok[1][1] <= 900:
                return ok
            return None
        # Daily rollover can interrupt the lobby even after room selection.
        daily_reward = (self.last_action in ('选择富豪场', '匹配', '开始', '准备', '重新匹配')
                        and any(t.replace(',', '') == '300000' and 860 <= x <= 1060
                                and 550 <= y <= 620 for t, (x, y) in rows))
        if self.convert and (daily_reward or self.last_action in ('转换', '确认转换', '下一步', 'settled', '')):
            coins = [p for t, p in rows if t == '竞拍硬币']
            if len(coins) == 1:
                x, y = coins[0]
                title = any(t == '获得' and abs(px - x) < 100 and py < y for t, (px, py) in rows)
                confirm = button('确认硬币到账', ('确认', '确定'), y + 30)
                if title and confirm and abs(confirm[1][0] - x) < 140:
                    return confirm
        if research_page(text):
            if self.convert and self.last_action in ('', 'settled', '下一步'):
                return button('转换', ('下一步',), 720, 960)
            if self.convert and self.last_action == '转换':
                return button('确认转换', ('确认', '确定', '确认转换', '确认转化'))
            return None
        if self.last_action in ('下一步', '转换') and ('藏品' in text or (
                self.last_action == '转换' and '物品' in text and '竞拍硬币' in text)) and any(
                x in text for x in ('转换', '转化', '折算', '出售')):
            if self.convert:
                return button('确认转换' if self.last_action == '转换' else '转换',
                              ('确认', '确定', '确认转换', '确认出售', '全部转换', '下一步'))
            return None
        if self.finishing:
            return None
        joined = self.last_action in ('匹配', '开始', '确认入场', '准备', '重新匹配', '关闭匹配提示', '关闭客户端提示')
        if joined:
            retry = button('重新匹配', ('重新匹配', '再次匹配', '继续匹配'), 400)
            if retry:
                return retry
            if any(x in text for x in ('拒绝匹配', '拒绝了匹配', '匹配失败', '匹配已取消',
                                       '未确认匹配', '拒绝了邀请', '拒绝加入', '准备超时')):
                return button('关闭匹配提示', ('确定', '确认', '知道了'), 400)
        if '已准备' in text or '取消准备' in text:
            return None
        if '取消匹配' in text or '匹配中' in text:
            if self.last_action == '准备':
                self.requeued = True
            return None
        rich = '富豪场' in text
        other = '大众场' in text or '新贵场' in text
        fee = text.replace(',', '').replace('.', '')
        if '入场费' in text and '100000' not in fee and '10万' not in fee:
            return None
        if joined or (rich and not other):
            ready = button('准备', ('准备', '准备就绪', '确认准备'), 450)
            if ready and not (other and not rich):
                return ready
        if joined and rich and '入场费' in text:
            confirm = button('确认入场', ('确认', '确定', '确认入场'))
            if confirm:
                return confirm
        if any(t in ('拒绝', '准备', '取消', '确认', '确定') for t, _ in rows):
            return None
        if not rich:
            return None
        match = button('匹配', ('匹配', '开始匹配', '快速匹配', '匹配对手'), 500)
        start = button('开始', ('开始拍卖', '开始竞拍', '开始游戏', '进入拍卖',
                              '开始挑战', '开始对局', '进入游戏', '开始'), 650, 960)
        if not match and not start:
            return None
        if self.last_action not in ('选择富豪场', '匹配', '开始') and other:
            return button('选择富豪场', ('富豪场',), 0)
        return match or start
