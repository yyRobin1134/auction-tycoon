import re
from dataclasses import dataclass
from unicodedata import normalize

import cv2

from .strategy import BID_STEP, STARTING_BID, Clue, Evidence, Phase


MONEY = r'(?:[1-9][0-9]{0,2}(?:[,.][0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:万)?'
RANGE = re.compile(rf'(?<![\d,.])({MONEY})(?:[-–—~至到])({MONEY})(?![\d,.])')
CATEGORIES = ('战术装备', '工业物资', '珠宝饰品', '音像文件', '收藏纪念', '日用服饰')
GRADES = ('z', 's', 'a', 'b', 'c')
SPEND_LABELS = ('本局投入', '本局花费', '总花费', '本局支出', '当前花费', '支出')
SNIPE_TITLE = re.compile(r'^确认支付([\d,]+)进行抢拍\??$')


def clean(text: str) -> str:
    return re.sub(r'\s+', '', normalize('NFKC', text)).casefold()


_THOUSAND_GROUPED = re.compile(r'^[1-9][0-9]{0,2}(?:[,.][0-9]{3})+$')
_DECIMAL_AMOUNT = re.compile(r'^([1-9][0-9]{0,2}(?:[,.][0-9]{3})+|[0-9]+)\.([0-9]{1,2})$')


def _strip_separators(text: str) -> int:
    return int(text.replace(',', '').replace('.', ''))


def amount(text: str, *, allow_decimal: bool = False) -> int | None:
    text = clean(text)
    if not re.fullmatch(MONEY, text):
        return None
    if text.endswith('万'):
        body = text[:-1]
        if _THOUSAND_GROUPED.fullmatch(body):
            value = _strip_separators(body) * 10_000
        else:
            whole, _, fraction = body.partition('.')
            if not re.fullmatch(r'(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[0-9]+)', whole) or len(fraction) > 4:
                return None
            value = int(whole.replace(',', '')) * 10_000 + int(fraction.ljust(4, '0'))
        return value if value <= 100_000_000 else None
    if _THOUSAND_GROUPED.fullmatch(text):
        value = _strip_separators(text)
    elif '.' not in text:
        value = int(text.replace(',', ''))
    elif allow_decimal and (match := _DECIMAL_AMOUNT.fullmatch(text)):
        whole = _strip_separators(match[1]) if _THOUSAND_GROUPED.fullmatch(match[1]) else int(match[1].replace(',', ''))
        value = round(whole + int(match[2]) / (10 ** len(match[2])))
    else:
        return None
    return value if value <= 100_000_000 else None


@dataclass(frozen=True)
class Text:
    value: str
    x: int
    y: int

    @property
    def point(self) -> tuple[int, int]:
        return self.x, self.y


@dataclass(frozen=True)
class ClueCard:
    slot: int
    text: str
    price: int | None
    highest: int | None
    status: str


@dataclass(frozen=True)
class View:
    phase: Phase
    evidence: Evidence
    round_no: int | None = None
    seconds: int | None = None
    spend: int | None = None
    balance: int | None = None
    clues: tuple[Clue, ...] = ()
    highest: int | None = None
    starting: int | None = None
    draft: int | None = None
    remaining: int | None = None
    add: tuple[int, int] | None = None
    add_large: tuple[int, int] | None = None
    subtract: tuple[int, int] | None = None
    confirm: tuple[int, int] | None = None
    leader_is_self: bool | None = None
    detail_close: tuple[int, int] | None = None
    candidate_panel: bool = False
    purchases: int | None = None
    clue_panel: bool = False
    open_clues: tuple[int, int] | None = None
    continue_button: tuple[int, int] | None = None
    bid_rejected: bool = False
    clue_cards: tuple[ClueCard, ...] = ()
    own_offer: int | None = None
    snipe_button: tuple[int, int] | None = None
    snipe_cost: int | None = None
    snipe_confirm_button: tuple[int, int] | None = None
    snipe_cancel_button: tuple[int, int] | None = None
    snipe_modal_cost: int | None = None
    snipe_modal: bool = False


@dataclass(frozen=True)
class FinalRoiAnchors:
    """终拍盘面冻结后缓存的固定控件坐标与静态证据，供高频极速环复用。"""
    round_no: int | None
    spend: int | None
    balance: int | None
    starting: int | None
    add: tuple[int, int] | None
    add_large: tuple[int, int] | None
    subtract: tuple[int, int] | None
    confirm: tuple[int, int] | None
    evidence: Evidence


def inside(words: list[Text], x1: int, y1: int, x2: int, y2: int) -> list[Text]:
    return [word for word in words if x1 <= word.x <= x2 and y1 <= word.y <= y2]


def join_lines(words: list[Text], row_gap: int = 10) -> list[tuple[int, int, str]]:
    """按纵向位置合并同一行的 OCR 片段，避免跨箱拆开数字或错位排序。"""
    if not words:
        return []
    ordered = sorted(words, key=lambda word: (word.y, word.x))
    rows: list[list[Text]] = []
    for word in ordered:
        if rows and abs(word.y - rows[-1][0].y) <= row_gap:
            rows[-1].append(word)
        else:
            rows.append([word])
    joined = []
    for row in rows:
        row.sort(key=lambda word: word.x)
        joined.append((row[0].y, row[0].x, ''.join(word.value for word in row)))
    return joined


def exact(words: list[Text], labels: tuple[str, ...]) -> Text | None:
    matches = [word for word in words if word.value in labels]
    return matches[0] if len(matches) == 1 else None


def number(words: list[Text], labels: tuple[str, ...] = ()) -> int | None:
    values = set()
    for word in words:
        value = word.value
        for label in labels:
            if value.startswith(label):
                value = value.removeprefix(label).lstrip(':')
                break
        parsed = amount(value)
        if parsed is not None:
            values.add(parsed)
    return next(iter(values)) if len(values) == 1 else None


def button_is_lit(image, x: int, y: int) -> bool:
    if image is None:
        return True
    area = image[y - 14:y + 14, x - 45:x + 45]
    return int((area.min(axis=2) > 220).sum()) >= 120


def player_badge(image, x: int, y: int) -> str | None:
    hsv = cv2.cvtColor(image[y - 17:y + 17, x - 17:x + 17], cv2.COLOR_RGB2HSV)
    hue, saturation, value = hsv.transpose(2, 0, 1)
    visible = (saturation > 150) & (value > 135)
    red = ((hue <= 9) | (hue >= 172)) & visible
    rivals = (((hue >= 10) & (hue <= 36)) | ((hue >= 86) & (hue <= 164))) & visible
    if red.sum() >= 150 and rivals.sum() <= 60:
        return 'red'
    if rivals.sum() >= 230 and red.sum() <= 60:
        return 'rival'
    return None


def leader_is_self(image) -> bool | None:
    if image is None:
        return None

    if player_badge(image, 103, 171) != 'red':
        return None
    leader = player_badge(image, 1755, 290)
    return leader == 'red' if leader else None


def own_ranked_offer(words: list[Text], image) -> int | None:
    if image is None or player_badge(image, 103, 171) != 'red':
        return None
    rows = (290, 397, 504, 611)
    badges = tuple(player_badge(image, 1755, y) for y in rows)
    if badges.count('red') != 1 or badges.count('rival') != 3:
        return None
    y = rows[badges.index('red')]
    return number(inside(words, 1500, y - 32, 1715, y + 32))


def red_outline(image) -> tuple[int, int] | None:
    x0, y0 = 267, 237
    roi = image[y0:913, x0:1080]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    hue, saturation, value = hsv.transpose(2, 0, 1)
    red = (((hue <= 9) | (hue >= 173)) & (saturation > 145) & (value > 80)).astype('uint8')
    _, _, stats, centers = cv2.connectedComponentsWithStats(red)
    regions = [(int(area), int(x) + x0, int(y) + y0)
               for (left, top, width, height, area), (x, y) in zip(stats[1:], centers[1:])
               if 45 <= width <= 340 and 45 <= height <= 340 and area > 900]
    if not regions:
        return None
    _, x, y = max(regions)
    return x, y


def evidence_from(words: list[Text]) -> Evidence:
    ranges = inside(words, 410, 120, 950, 220)
    labels = ('参考估值', '估值区间', '预估价值', '参考价值', '估价范围', '估值范围')
    if not any(any(label in word.value for label in labels) for word in ranges):
        ranges = [word for word in ranges if re.fullmatch(RANGE, word.value)]
    bounds = set()
    for word in ranges:
        match = RANGE.search(word.value)
        if match:
            low, high = map(amount, match.groups())
            if low is not None and high is not None and low <= high and high > 0:
                bounds.add((low, high))
    category_totals: dict[str, set[int]] = {}
    grade_totals: dict[str, set[int]] = {}
    largest = 0
    average = set()
    candidate = any('可能为以下藏品' in word.value for word in inside(words, 1100, 30, 1550, 100))
    if candidate:
        candidate_average = number(inside(words, 1195, 860, 1780, 925), ('所有藏品平均价值',))
        if candidate_average is not None:
            average.add(candidate_average)
    for _, _, line in join_lines(words):
        match = re.search(rf'(?:总价值|价值总和|总价|平均价值|单件价值|价值)(?:为|是|:)?({MONEY})[。.!]?$', line)
        allow_dec = '平均' in line
        value = amount(match[1], allow_decimal=allow_dec) if match else None
        if value is None:
            continue
        if '候选' in line and '平均价值' in line:
            average.add(value)
        if any(key in line for key in ('最高价值', '占格最多')) and any(key in line for key in ('藏品', '单件')):
            largest = max(largest, value)
        if not any(label in line for label in ('总价值', '价值总和', '总价')) or '平均' in line:
            continue
        categories = [category for category in CATEGORIES if category in line]
        grades = [grade for grade in GRADES if grade + '级' in line]
        if '所有藏品' in line and not categories and not grades and '占格' not in line:
            largest = max(largest, value)
        if len(categories) == 1 and not grades:
            category_totals.setdefault(categories[0], set()).add(value)
        if len(grades) == 1 and not categories:
            grade_totals.setdefault(grades[0], set()).add(value)
    return Evidence(
        next(iter(bounds)) if len(bounds) == 1 else None,
        {name: next(iter(values)) for name, values in category_totals.items() if len(values) == 1},
        {name: next(iter(values)) for name, values in grade_totals.items() if len(values) == 1},
        largest, next(iter(average)) if len(average) == 1 else None,
    )


def read_clues(words: list[Text], phase: Phase, image) -> tuple[Clue, ...]:
    verbs = ('购买', '购', '购买线索', '领取', '免费领取') if phase == 'buy' else ('出价', '加价', '竞拍', '竞价')
    clues = []
    for slot in range(3):
        top = 233 + 215 * slot
        row = inside(words, 1310, top, 1820, top + 215)
        button = exact(inside(row, 1615, top + 85, 1820, top + 204), verbs)
        if button is None or not button_is_lit(image, button.x, button.y):
            continue
        title = ''.join(text for _, _, text in join_lines(inside(row, 1310, top, 1790, top + 86))).rstrip('。.!?')
        price_row = inside(row, 1330, button.y - 24, 1620, button.y + 22)
        free = phase == 'buy' and (button.value == '免费领取' or exact(price_row, ('免费',)) is not None)
        price = 0 if free else number(price_row, ('价格', '最低出价', '下次出价', '竞拍价'))
        # A rival's current offer is usually above the next-bid row. Reject ambiguous rows.
        if title and price is not None and (phase == 'buy' or price > 0):
            highest = number(inside(row, 1340, top + 89, 1610, button.y - 28), ('当前出价', '最高价'))
            if highest is None or price > highest:
                clues.append(Clue(slot, title, price, button.point, highest))
    return tuple(clues)


def read_clue_cards(words: list[Text], phase: Phase, image, purchased: bool = False) -> tuple[ClueCard, ...]:
    verbs = ('购买', '购', '购买线索', '领取', '免费领取') if phase == 'buy' else ('出价', '加价', '竞拍', '竞价')
    available = {clue.slot for clue in read_clues(words, phase, image)}
    cards = []
    for slot in range(3):
        top = 233 + 215 * slot
        row = inside(words, 1310, top, 1820, top + 215)
        button_row = inside(row, 1615, top + 85, 1820, top + 204)
        button = exact(button_row, verbs)
        disabled = exact(button_row, ('已达上限',))
        title = ''.join(text for _, _, text in join_lines(inside(row, 1310, top, 1790, top + 86))).rstrip('。.!?')
        anchor = button or disabled
        price = highest = None
        if anchor or title:
            button_y = anchor.y if anchor else top + 180
            price_row = inside(row, 1330, button_y - 24, 1620, button_y + 22)
            free = phase == 'buy' and ((anchor and anchor.value == '免费领取') or exact(price_row, ('免费',)) is not None)
            price = 0 if free else number(price_row, ('价格', '最低出价', '下次出价', '竞拍价'))
            if phase == 'clue':
                highest = number(inside(row, 1340, top + 89, 1610, button_y - 28), ('当前出价', '最高价'))
        if purchased and image is not None and title:
            # 购买绿勾位于卡片右侧，和藏品图标区域分开。
            receipt = cv2.cvtColor(image[top + 70:top + 200, 1660:1820], cv2.COLOR_RGB2HSV)
            if cv2.countNonZero(cv2.inRange(receipt, (45, 150, 125), (100, 255, 255))) >= 1500:
                cards.append(ClueCard(slot, title, price, highest, 'purchased'))
                continue
        if disabled or (button and not button_is_lit(image, button.x, button.y)):
            status = 'disabled'
        elif slot in available:
            status = 'available'
        else:
            status = 'unreadable'
        cards.append(ClueCard(slot, title or '未识别', price, highest, status))
    return tuple(cards)


def _read_snipe_entry(words: list[Text], image) -> tuple[tuple[int, int] | None, int | None]:
    height, width = image.shape[:2] if image is not None else (1080, 1920)
    button = exact([word for word in words if word.y >= height * 900 / 1080], ('提前竞拍',))
    if button is None or not button_is_lit(image, button.x, button.y):
        return None, None
    prices = [word for word in words if button.x - width * 420 / 1920 <= word.x < button.x
              and abs(word.y - button.y) <= height * 45 / 1080]
    return button.point, number(prices)


def _read_snipe_modal(words: list[Text], image, evidence: Evidence, expecting_snipe: bool) -> View | None:
    height, width = image.shape[:2] if image is not None else (1080, 1920)
    middle = [word for word in words if width * .2 <= word.x <= width * .8 and height * .22 <= word.y <= height * .68]
    prompts = [(y, text) for y, _, text in join_lines(middle)
               if ('确认支付' in text and '进行抢拍' in text)
               or (expecting_snipe and ('确认支付' in text or '进行抢拍' in text))]
    if not prompts:
        return None
    if len(prompts) != 1:
        return View('unknown', evidence, snipe_modal=True)
    y, title = prompts[0]
    row = sorted((word for word in middle if abs(word.y - y) <= 10), key=lambda word: word.x)
    start = next((word for word in row if '确认支付' in word.value or word.value.startswith('确认')), row[0])
    end = next((word for word in reversed(row) if '抢拍' in word.value), row[-1])
    center = (start.x + end.x) / 2
    below = [word for word in words if height * 60 / 1080 <= word.y - y <= height * 280 / 1080
             and abs(word.x - center) <= width * .26]
    cancel = exact([word for word in below if word.x < center], ('取消',))
    confirm = exact([word for word in below if word.x > center], ('确认',))
    match = SNIPE_TITLE.fullmatch(title)
    balance = number(inside(words, 1510, 24, 1765, 92), ('余额', '竞拍硬币'))
    spend = number(inside(words, 1250, 150, 1710, 220), SPEND_LABELS)
    return View('unknown', evidence, spend=spend, balance=balance, snipe_modal=True,
                snipe_cancel_button=cancel.point if cancel else None,
                snipe_confirm_button=confirm.point if confirm else None,
                snipe_modal_cost=amount(match[1]) if match else None)


def read_view(raw_words: list[Text], image=None, read_highest=None, read_timer=None, read_spend=None, *,
              expecting_snipe: bool = False) -> View:
    words = [Text(clean(word.value), word.x, word.y) for word in raw_words]
    evidence = evidence_from(words)
    if (modal := _read_snipe_modal(words, image, evidence, expecting_snipe)) is not None:
        return modal
    top = inside(words, 640, 12, 1315, 116)
    bottom = inside(words, 1135, 950, 1850, 1050)
    title = ''.join(word.value for word in sorted(top, key=lambda word: word.x))
    overlay = inside(words, 420, 110, 1500, 910)
    result_title = inside(words, 750, 135, 1180, 272)
    result_values = inside(words, 390, 330, 765, 570)
    if (any(word.value in ('bidwon', 'bidlost', 'bidiost', 'bidlose', '满载而归', '失之交臂', '焉知非福', '竞拍结算')
            for word in result_title)
            and any('盲盒价值' in word.value for word in result_values)):
        return View('settlement', evidence)
    rejection = next((word for word in inside(overlay, 590, 290, 1370, 680)
                      if '出价过低' in word.value), None)
    if rejection is not None:
        message = ''.join(word.value for word in overlay if abs(word.y - rejection.y) <= 22)
        close = exact(inside(overlay, 790, rejection.y + 35, 1140, rejection.y + 155), ('确定',))
        if '重新出价' in message and close and button_is_lit(image, close.x, close.y):
            return View('unknown', evidence, detail_close=close.point, bid_rejected=True)
        return View('unknown', evidence)
    if any(word.value in ('确认购买', '确认竞拍', '出价过低', '余额不足', '网络异常', '确认离开') for word in overlay):
        return View('unknown', evidence)

    tabs = inside(words, 1055, 30, 1490, 101)
    if exact(tabs, ('记录',)) and exact(tabs, ('表格',)):
        return View('unknown', evidence, detail_close=(1773, 64), clue_panel=True)

    confirm = exact(bottom, ('确认出价',))
    final_right = confirm or exact(bottom, ('请提高出价', '出价次数不足', '出价次数用尽', '已领先'))
    minimum = exact(bottom, ('最低出价',))
    controls = inside(words, 1130, 738, 1820, 867)
    plus = exact(controls, ('+500,000', '+500000', '+50万'))
    draft_words = inside(words, 1325, 667, 1640, 735)
    count_words = inside(words, 1270, 882, 1690, 951)
    final_header = '最终拍卖' in title and '出价阶段' in title
    final_controls = plus and any('我的出价' in word.value for word in draft_words) and any(
        '可出价次数' in word.value for word in count_words
    )
    open_clues = exact(inside(words, 790, 963, 1630, 1052), ('已有线索', '线索'))
    clue_button = open_clues.point if open_clues else None
    phase: Phase = 'unknown'
    if final_header or final_controls or (final_right and minimum):
        phase = 'final'
    elif any(label in title for label in ('公共线索', '线索公示', '线索公开', '公示阶段')):
        phase = 'public'
    elif any(label in title for label in ('个人线索', '线索购买', '购买线索')):
        phase = 'buy'
    elif '线索拍卖' in title or '线索竞拍' in title:
        phase = 'clue'
    else:
        # Some language layouts put the stage subtitle immediately above the cards.
        cards = inside(words, 1135, 228, 1850, 902)
        if sum(word.value in ('购买', '购买线索', '免费领取') for word in cards) >= 2:
            phase = 'buy'
        elif sum(word.value in ('出价', '竞拍', '竞价', '加价') for word in cards) >= 2:
            phase = 'clue'

    round_match = re.search(r'第([1-4一二三四])(?:回合|轮)', title)
    round_no = None
    if round_match:
        mark = round_match[1]
        round_no = int(mark) if mark.isascii() else '一二三四'.index(mark) + 1
    time_text = inside(top, 917, 30, 1000, 100)
    seconds = number([Text(word.value.rstrip(')秒'), word.x, word.y) for word in time_text])
    if seconds is None and read_timer is not None and phase in ('buy', 'clue', 'public', 'final'):
        seconds = amount(clean(read_timer()).rstrip(')秒'))
    if seconds is not None and seconds > 60:
        seconds = None
    balance = number(inside(words, 1510, 24, 1765, 92), ('余额', '竞拍硬币'))
    spend_words = inside(words, 1250, 150, 1710, 220)
    spend = number(spend_words, SPEND_LABELS)
    if (spend is None and read_spend is not None and phase != 'unknown'
            and any(word.value in SPEND_LABELS for word in spend_words)):
        spend = amount(read_spend())
    if any('可能为以下藏品' in word.value for word in inside(words, 1100, 30, 1550, 100)):
        return View('unknown', evidence, round_no, seconds, candidate_panel=True, detail_close=(1792, 67))
    proceed = exact(inside(bottom, 1480, 960, 1810, 1045), ('继续',)) if phase in ('buy', 'public') else None
    continue_button = proceed.point if proceed and button_is_lit(image, proceed.x, proceed.y) else None
    snipe_button, snipe_cost = _read_snipe_entry(words, image) if phase in ('buy', 'public', 'clue') else (None, None)
    if phase in ('buy', 'clue'):
        purchases = None
        if phase == 'buy':
            for word in count_words:
                purchase_count = re.fullmatch(r'本轮已购(?:[:：])?([0-9])/[1-9]', word.value)
                if purchase_count:
                    purchases = int(purchase_count[1])
        clues = () if purchases else read_clues(words, phase, image)
        return View(phase, evidence, round_no, seconds, spend, balance, clues, purchases=purchases,
                    open_clues=clue_button, continue_button=continue_button,
                    clue_cards=read_clue_cards(words, phase, image, purchased=bool(purchases)),
                    snipe_button=snipe_button, snipe_cost=snipe_cost)
    if phase != 'final':
        return View(phase, evidence, round_no, seconds, spend, balance, open_clues=clue_button,
                    continue_button=continue_button, snipe_button=snipe_button, snipe_cost=snipe_cost)

    minus = exact([word for word in controls if word.value.startswith('-') and amount(word.value[1:]) == BID_STEP],
                  ('-500,000', '-500000', '-50万'))
    plus_large = exact(controls, ('+2,000,000', '+2000000', '+200万'))
    highest = number(inside(words, 1500, 255, 1735, 322), ('最高出价', '最高报价'))
    if highest is None and read_highest is not None:
        highest = amount(read_highest())
    draft = number(draft_words, ('我的出价', '当前出价', '当前报价', '拟出价', '出价'))
    start = None
    for word in inside(words, 1135, 235, 1820, 750):
        if word.value.startswith('起拍价'):
            start = amount(word.value.removeprefix('起拍价').lstrip(':'))
    remains = []
    for word in count_words:
        match = re.search(r'(?:剩余(?:可)?出价|可出价|还可出价)(?:次数)?:?([0-5])(?:次|$)', word.value)
        if match:
            remains.append(int(match[1]))
    remaining = remains[0] if len(set(remains)) == 1 else None
    if remaining is None:
        count = number(inside(words, 1530, 885, 1600, 951))
        if count is not None and count <= 5:
            remaining = count
    if highest == 0 and draft == STARTING_BID and remaining == 5 and start is None:
        start = STARTING_BID
    return View(phase, evidence, round_no, seconds, spend, balance, highest=highest, starting=start,
                draft=draft, remaining=remaining, add=plus.point if plus else None,
                add_large=plus_large.point if plus and plus_large else None,
                subtract=minus.point if minus else None, confirm=confirm.point if plus and confirm else None,
                leader_is_self=leader_is_self(image), open_clues=clue_button,
                own_offer=own_ranked_offer(words, image))


def read_final_fast_view(image, anchors: FinalRoiAnchors, read_line, *, digit_ocr=None) -> View | None:
    """终拍冻结后的 4 区域高频极速解析：遇结算、弹窗或任一关键字段异常时返回 None 以自动回退全屏 OCR。"""
    if image is None or image.shape[:2] != (1080, 1920):
        return None
    if player_badge(image, 103, 171) != 'red':
        return None
    leader = player_badge(image, 1755, 290)
    if leader not in ('red', 'rival'):
        return None
    if (anchors.add is None or anchors.subtract is None or anchors.confirm is None
            or anchors.spend is None or anchors.balance is None):
        return None

    def _read_roi(crop, threshold: float, kind: str) -> str:
        if digit_ocr is not None:
            pred = digit_ocr.predict(crop, kind=kind)
            if pred is not None:
                return pred
        return read_line(crop, threshold)

    highest = amount(clean(_read_roi(image[268:316, 1540:1715], 0.78, 'money')).rsplit(':', 1)[-1])
    sec_text = clean(_read_roi(image[38:88, 926:988], 0.78, 'timer')).rstrip(')秒')
    seconds = amount(sec_text)
    if seconds is not None and seconds > 60:
        seconds = None
    draft_raw = clean(_read_roi(image[672:730, 1464:1665], 0.75, 'money')).rsplit(':', 1)[-1]
    draft = amount(draft_raw)
    rem_raw = clean(_read_roi(image[885:948, 1545:1620], 0.75, 'remaining'))
    rem_token = rem_raw.rsplit(':', 1)[-1].rstrip('次')
    rem_match = re.fullmatch(r'[0-5]', rem_token)
    remaining = int(rem_match[0]) if rem_match else None
    if highest is None or seconds is None or draft is None or remaining is None:
        return None

    own_offer: int | None = highest if (leader == 'red' and highest > 0) else None
    if leader == 'rival':
        for y in (290, 397, 504, 611):
            if player_badge(image, 1755, y) == 'red':
                own_offer = amount(clean(_read_roi(image[y - 26:y + 26, 1535:1715], 0.76, 'money')).rsplit(':', 1)[-1])
                break

    add_pt = anchors.add if button_is_lit(image, *anchors.add) else None
    if add_pt is None:
        return None
    add_large_pt = (anchors.add_large if (anchors.add_large and button_is_lit(image, *anchors.add_large))
                    else None)
    sub_pt = anchors.subtract if button_is_lit(image, *anchors.subtract) else None
    conf_pt = anchors.confirm if button_is_lit(image, *anchors.confirm) else None
    return View(
        'final',
        anchors.evidence,
        anchors.round_no,
        seconds,
        anchors.spend,
        anchors.balance,
        highest=highest,
        starting=anchors.starting,
        draft=draft,
        remaining=remaining,
        add=add_pt,
        add_large=add_large_pt,
        subtract=sub_pt,
        confirm=conf_pt,
        leader_is_self=(leader == 'red'),
        own_offer=own_offer,
    )
