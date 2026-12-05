import re
from dataclasses import dataclass

from .screen import CATEGORIES, GRADES, MONEY, Text, amount, clean, inside
from .strategy import clue_priority


@dataclass(frozen=True)
class Fact:
    scope: str
    group: str
    metric: str
    value: int


METRICS = (
    ('per_cell', r'(?:每格的?(?:均价|平均价值|平均价格)|(?:平均|均值)每格(?:价值|价格))', ''),
    ('per_item', r'平均(?:单件|每件)?(?:价值|价格|单价)|平均单价|单件均价', ''),
    ('total', r'总价值|价值总和|总价', ''),
    ('cells', r'总占格(?:数|数量)?|占格总数|总格数', '格'),
    ('count', r'总数量|总件数|件数|数量', '件'),
)
METRIC_NAMES = {'cells': '总占格', 'count': '总件数', 'per_item': '单件均价', 'per_cell': '每格均价',
                'total': '总价值', 'known_item': '单件价值', 'complete': '已揭示全部轮廓和品质'}
COMPLEMENT = {'count': 'per_item', 'per_item': 'count', 'cells': 'per_cell', 'per_cell': 'cells'}
QUESTION_METRICS = tuple((metric, re.compile(rf'(?:{label})(?:为|是|有|[:=])?\??(?:{unit})?$'))
                         for metric, label, unit in METRICS)
CATEGORY_ALIASES = {'服饰日用': '日用服饰'}
RECORD_PREFIX = re.compile(r'^(?:公共线索|个人线索|竞拍线索|线索)[:：]')
WHOLE_SUBJECT = re.compile(r'^(?:(?:本局|全场|整盒|盲盒内|盲盒中)(?:的)?(?:所有|全部)?|所有|全部)藏品')


def is_highest_shape_clue(raw: str) -> bool:
    line = clean(raw)
    return bool(re.search(r'显示(?:随机)?(?:1|一)件(?:最高品质|品质最高)(?:的)?藏品的轮廓', line))


def is_highest_complete_clue(raw: str) -> bool:
    line = clean(raw)
    qualities = ('最高品质', '品质最高', '最高稀有度', '稀有度最高')
    return ('藏品' in line and any(key in line for key in qualities)
            and any(key in line for key in ('完整信息', '完整情报')))


def clue_title_key(raw: str) -> str:
    return clean(raw).replace(',', '').replace('、', '').rstrip('。.!?')


def match_highest_item_cells(raw: str) -> re.Match[str] | None:
    """识别一件最高品质藏品的占格问答。"""
    return re.fullmatch(r'随机(?:显示|选择)?(?:1|一)件(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?藏品(?:的)?'
                        r'(?:占格数(?:量)?|占格|所占格数|占用格数)(?:为|是|[:=])?(?:([1-9][0-9]?)格|\??格?)',
                        clue_title_key(raw))


def question_metric(line: str) -> str | None:
    return next((kind for kind, pattern in QUESTION_METRICS if pattern.search(line)), None)


def is_all_grade_outlines(line: str) -> bool:
    return bool(re.fullmatch(r'(?:显示|揭示)(?:所有|全部)[sz]级藏品的轮廓', line))


def clue_scope(line: str) -> tuple[str, str] | None:
    for alias, category in CATEGORY_ALIASES.items():
        line = line.replace(alias, category)
    categories = [category for category in CATEGORIES if category in line]
    grades = [grade.upper() for grade in GRADES if grade + '级' in line]
    size = re.search(r'占格(?:恰好为|为|等于)?([0-9]{1,2})格(?:的)?藏品', line)
    scopes = [('category', category) for category in categories] + [('grade', grade) for grade in grades]
    if size:
        scopes.append(('size', size[1]))
    if scopes:
        return scopes[0] if len(scopes) == 1 else None
    subject = RECORD_PREFIX.sub('', line)
    whole = WHOLE_SUBJECT.match(subject)
    if whole and not any(qualifier in subject[whole.end():] for qualifier in ('品类', '类藏品', '品质', '级藏品')):
        return 'all', ''
    return None


def parse_fact(raw: str) -> Fact | None:
    line = clean(raw).rstrip('。.!')
    if '藏品' not in line or '?' in line:
        return None
    key = clue_scope(line)
    if (key is not None and key[0] == 'category' and '已揭示' in line and '全部藏品' in line
            and '品质' in line and '轮廓' in line):
        return Fact(*key, 'complete', 1)
    # A random subset cannot establish a total for the box or for a category.
    subset = '随机' in line
    for metric, label, unit in METRICS:
        raw_amount = r'[0-9]{1,3}' if unit else MONEY
        match = re.search(rf'(?:{label})(?:为|是|有|[:=])?({raw_amount}){unit}$', line)
        if match is None:
            continue
        if key is None or subset:
            return None
        value = amount(match[1])
        if value is not None and (not unit or value <= 120):
            return Fact(*key, metric, value)
    if any(label in line for label in ('最高价值', '占格最多', '最高品质')):
        match = re.search(rf'价值(?:为|是|[:=])({MONEY})$', line)
        if match and (value := amount(match[1])) is not None:
            return Fact('all', '', 'known_item', value)
    return None


def assessed_clue(raw: str, facts: tuple[Fact, ...], visible_cells: int) -> tuple[int, str]:
    line = clean(raw).rstrip('。.!')
    whole = {fact.metric for fact in facts if fact.scope == 'all'}
    if ('total' in whole or {'count', 'per_item'} <= whole or {'cells', 'per_cell'} <= whole):
        return 0, '已有整盒价值'
    key = clue_scope(line)
    if parse_fact(raw) is not None:
        return 0, '卡面已显示结果'
    metric = question_metric(line)
    if key is None and metric is not None and '藏品' in line and '随机' not in line:
        return 0, '线索范围未识别'
    if key is not None and '藏品' in line and '随机' not in line:
        scope, group = key
        known = {fact.metric for fact in facts if (fact.scope, fact.group) == key}
        if metric is not None:
            if metric in known or 'total' in known:
                return 0, '该范围的数值已确认'
            if metric == 'total' and ({'count', 'per_item'} <= known or {'cells', 'per_cell'} <= known):
                return 0, '已有线索可算出小计'
            if COMPLEMENT.get(metric) in known:
                return 6 if scope == 'all' else 5, f'可与已知{METRIC_NAMES[COMPLEMENT[metric]]}合算价值'
            if metric == 'total':
                return (6 if scope == 'all' else 5 if group in ('S', 'Z') else 4), '直接确认价值'
            if group in ('S', 'Z') and metric in ('count', 'cells'):
                return 4, '约束高品质藏品的数量或面积'
        if ('complete' in known and '全部藏品' in line and '轮廓' in line and '品质' in line):
            return 0, '该品类的轮廓和品质已揭示'
    if '最高价值' in line and any(word in line for word in ('完整', '信息', '情报')):
        return 5, '核实最高价值藏品'
    if is_highest_complete_clue(line):
        return 5, '揭示一件最高品质藏品的完整信息'
    fields = sum(word in line for word in ('轮廓', '品质', '品类'))
    if '轮廓' in line and ('最高品质' in line or 's级' in line or 'z级' in line):
        return 4, '定位高品质藏品'
    if key and key[0] == 'category' and '全部藏品' in line and '轮廓' in line and fields >= 2:
        return 4, '补齐该品类的藏品轮廓'
    if '轮廓' in line and fields >= 2:
        return (3 if visible_cells < 90 else 2), '补充藏品轮廓和属性'
    return clue_priority(line), '补充盘面信息'


def read_facts(words: list[Text], clue_panel: bool = False) -> set[Fact]:
    area = inside(words, 1080 if clue_panel else 1320, 165 if clue_panel else 235, 1810, 990 if clue_panel else 925)
    # A revealed long clue can wrap to a second OCR line inside the same card.
    lines = sorted(area, key=lambda word: (word.y, word.x))
    facts = {fact for word in lines if (fact := parse_fact(word.value)) is not None}
    for start in lines:
        if not any(word in start.value for word in ('藏品', '已揭示')) or parse_fact(start.value) is not None:
            continue
        for part in lines:
            same_row = abs(part.y - start.y) <= 10 and part.x > start.x
            wrapped = 10 < part.y - start.y <= 38 and abs(part.x - start.x) <= 225
            if (same_row or wrapped) and (fact := parse_fact(start.value + part.value)) is not None:
                facts.add(fact)
    return facts
