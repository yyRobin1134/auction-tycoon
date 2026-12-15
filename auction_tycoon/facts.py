import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .screen import CATEGORIES, GRADES, MONEY, Text, amount, clean, inside, join_lines
from .strategy import BOARD_CAPACITY, clue_priority

if TYPE_CHECKING:
    from .board import BoardItem
    from .valuation import Collectible


@dataclass(frozen=True)
class Fact:
    scope: str
    group: str
    metric: str
    value: int


@dataclass(frozen=True)
class ParsedFact:
    """保留原始数字串和千位分组标记的线索解析结果。"""
    fact: Fact
    grouped: bool
    raw_token: str
    source_text: str = ''


_GROUPED_TOKEN = re.compile(r'^[1-9][0-9]{0,2}(?:[,.][0-9]{3})+$')


def _is_grouped_token(raw_token: str) -> bool:
    token = clean(raw_token)
    return token.endswith('万') or bool(_GROUPED_TOKEN.fullmatch(token))


METRICS = (
    ('per_cell', r'(?:(?:每格|单格)的?(?:均价|平均价值|平均价格)|(?:平均|均值)每格(?:价值|价格))', ''),
    ('per_item', r'平均(?:单件|每件)?(?:价值|价格|单价)|平均单价|单件均价', ''),
    ('total', r'总价值|价值总和|总价', ''),
    ('cells', r'总占格(?:数|数量)?|占格总数|总格数', '格'),
    ('count', r'总数量|总件数|件数|数量', '件'),
)
METRIC_NAMES = {'cells': '总占格', 'count': '总件数', 'per_item': '单件均价', 'per_cell': '每格均价',
                'total': '总价值', 'known_item': '单件价值', 'max_price': '最高单件价值',
                'highest_grade': '最高品质', 'max_cells': '最大单件占格', 'complete': '已揭示全部轮廓和品质',
                'attrs_revealed': '已揭示全部品质和品类'}
COMPLEMENT = {'count': 'per_item', 'per_item': 'count', 'cells': 'per_cell', 'per_cell': 'cells'}
QUESTION_METRICS = tuple((metric, re.compile(rf'(?:{label})(?:为|是|有|[:=])?\?*(?:{unit})?$'))
                         for metric, label, unit in METRICS)
CATEGORY_ALIASES = {'服饰日用': '日用服饰'}
RECORD_PREFIX = re.compile(r'^(?:公共线索|个人线索|竞拍线索|线索)[:：]')
WHOLE_SUBJECT = re.compile(r'^(?:(?:本局|全场|整盒|盲盒内|盲盒中)(?:的)?(?:所有|全部)?|所有|全部)藏品')


def is_highest_shape_clue(raw: str) -> bool:
    line = clue_title_key(raw)
    return bool(re.search(
        r'(?:显示|揭示)(?:随机)?(?:1|一)件(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?藏品(?:的)?'
        r'(?:轮廓(?:[和与及]?(?:品质|品类))?|(?:品质|品类)[和与及]?轮廓)$', line,
    ))


def is_highest_complete_clue(raw: str) -> bool:
    line = clean(raw)
    qualities = ('最高品质', '品质最高', '最高稀有度', '稀有度最高')
    return ('藏品' in line and any(key in line for key in qualities)
            and any(key in line for key in ('完整信息', '完整情报')))


def is_highest_value_reveal_clue(raw: str) -> bool:
    line = clean(raw)
    return ('藏品' in line and '最高价值' in line
            and any(key in line for key in ('轮廓', '品质', '品类', '完整信息', '完整情报')))


REVEAL_FIELDS = {'轮廓': 'outline', '品质': 'grade', '品类': 'category'}
ALL_REVEAL_FIELDS = frozenset((*REVEAL_FIELDS.values(), 'price'))
GRADE_REVEAL = re.compile(
    r'(?:显示|揭示)(?:所有|全部)?((?:[zsabc]级?[,、/和与及]?)*[zsabc]级)'
    r'(?:品质下)?(?:所有|全部)?藏品(?:的)?(?:所有|全部)?'
    r'(完整信息|完整情报|(?:轮廓|品质|品类)(?:[、,和与及]?(?:轮廓|品质|品类))*(?:信息)?)'
)


def grade_reveal_details(line: str) -> tuple[tuple[str, ...], frozenset[str]] | None:
    """识别单个或多个品质的全量揭示，保留已揭示的属性。"""
    match = GRADE_REVEAL.fullmatch(line)
    if match is None:
        return None
    grades = tuple(dict.fromkeys(grade.upper() for grade in re.findall(r'[zsabc]', match[1])))
    fields = ALL_REVEAL_FIELDS if match[2].startswith('完整') else frozenset(
        field for label, field in REVEAL_FIELDS.items() if label in match[2]
    )
    return grades, fields


def highest_value_reveal_fields(raw: str) -> frozenset[str]:
    if not is_highest_value_reveal_clue(raw):
        return frozenset()
    fields = clean(raw).partition('藏品')[2]
    if '完整信息' in fields or '完整情报' in fields:
        return ALL_REVEAL_FIELDS
    return frozenset(field for label, field in REVEAL_FIELDS.items() if label in fields)


def is_highest_grade_question(raw: str) -> bool:
    line = clean(raw)
    return bool(re.search(r'(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的?藏品)?(?:为|是|[:=])?\?*$', line))


def match_max_cells_clue(raw: str) -> re.Match[str] | None:
    """识别占格最多藏品的占格数问答。"""
    return re.fullmatch(
        r'(?:(?:本场|全场|整盒|随机(?:选择)?(?:1|一)件)(?:的)?)?'
        r'(?:占格最多|占用格数最多|最大占格)(?:的)?藏品(?:的)?'
        r'(?:占格数(?:量)?|占格|所占格数|占用格数)?(?:为|是|有|[:=])?(?:([1-9][0-9]?)格|\?*格?)',
        clue_title_key(raw),
    )


def clue_title_key(raw: str) -> str:
    return clean(raw).replace(',', '').replace('、', '').rstrip('。.!?')


def match_highest_item_cells(raw: str) -> re.Match[str] | None:
    """识别一件最高品质藏品的占格问答。"""
    return re.fullmatch(r'随机(?:显示|选择)?(?:1|一)件(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?藏品(?:的)?'
                        r'(?:占格数(?:量)?|占格|所占格数|占用格数)(?:为|是|[:=])?(?:([1-9][0-9]?)格|\?*格?)',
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
    size = re.search(r'占(?:格?(?:恰好为|为|等于)|格)([0-9]{1,2})格?(?:的)?藏品', line)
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


def scoped_reveal(line: str) -> tuple[tuple[str, str], frozenset[str]] | None:
    """识别确定作用域内全部藏品的属性揭示。"""
    match = re.fullmatch(
        r'(?:显示|揭示)(.+?藏品)(?:的)?(完整信息|完整情报|(?:轮廓|品质|品类)(?:[和与及]?(?:轮廓|品质|品类))*)',
        line,
    )
    if match is None or '随机' in match[1]:
        return None
    scope = clue_scope(match[1])
    if scope is None:
        return None
    fields = ALL_REVEAL_FIELDS if match[2].startswith('完整') else frozenset(
        field for label, field in REVEAL_FIELDS.items() if label in match[2]
    )
    return scope, fields


def parse_fact_details(raw: str) -> tuple[ParsedFact, ...]:
    """解析线索陈述句，保留多范围揭示和数字千位分组标记。"""
    line = RECORD_PREFIX.sub('', clean(raw).rstrip('。.!'))
    if '藏品' not in line or '?' in line:
        return ()
    if line.startswith('已') and (reveal := grade_reveal_details(line[1:])):
        grades, fields = reveal
        if 'outline' in fields or fields == {'grade', 'category'}:
            metric = 'complete' if 'outline' in fields else 'attrs_revealed'
            return tuple(ParsedFact(Fact('grade', grade, metric, 1), False, '') for grade in grades)
    if m_rev := re.search(
        r'已揭示(.+?)品类下全部藏品的(完整信息|完整情报|轮廓和品质|品质和轮廓|品质与品类信息|品质与品类|轮廓)',
        line,
    ):
        cat_text = m_rev[1]
        for alias, category in CATEGORY_ALIASES.items():
            cat_text = cat_text.replace(alias, category)
        cats = [cat for cat in CATEGORIES if cat in cat_text]
        if cats:
            metric = 'complete' if ('轮廓' in m_rev[2] or '完整' in m_rev[2]) else 'attrs_revealed'
            return tuple(ParsedFact(Fact('category', cat, metric, 1), False, '') for cat in cats)
    key = clue_scope(line)
    if (key is not None and key[0] == 'category' and '已揭示' in line and '全部藏品' in line
            and '品质' in line and '轮廓' in line):
        return (ParsedFact(Fact(*key, 'complete', 1), False, ''),)
    # A random subset cannot establish a total for the box or for a category.
    subset = '随机' in line
    for metric, label, unit in METRICS:
        raw_amount = r'[0-9]{1,3}' if unit else MONEY
        match = re.search(rf'(?:{label})(?:为|是|有|[:=])?({raw_amount}){unit}$', line)
        if match is None:
            continue
        if key is None or subset:
            return ()
        value = amount(match[1], allow_decimal=metric in ('per_item', 'per_cell'))
        if value is not None and (not unit or value <= BOARD_CAPACITY):
            source_text = raw if metric in ('per_item', 'per_cell') else ''
            return (ParsedFact(Fact(*key, metric, value), _is_grouped_token(match[1]), match[1], source_text),)
    highest_grade = re.search(
        r'(?:最高品质|品质最高|最高稀有度|稀有度最高)(?:的)?(?:藏品)?(?:为|是|[:=])([zsabc])(?:级)?$',
        line,
    )
    if highest_grade:
        return (ParsedFact(Fact('grade', highest_grade[1].upper(), 'highest_grade', 1), False, ''),)
    max_cells = re.search(
        r'(?:占格最多|占用格数最多|最大占格)(?:的)?藏品(?:的)?'
        r'(?:占格数(?:量)?|占格|所占格数|占用格数)?(?:为|是|有|[:=])([1-9][0-9]?)格$',
        line,
    )
    if max_cells:
        value = int(max_cells[1])
        if 1 <= value <= BOARD_CAPACITY:
            return (ParsedFact(Fact('all', '', 'max_cells', value), False, max_cells[1]),)
    if '最高价值' in line:
        match = re.search(rf'价值(?:为|是|[:=])({MONEY})$', line)
        if match and (value := amount(match[1])) is not None:
            return (ParsedFact(Fact('all', '', 'max_price', value), _is_grouped_token(match[1]), match[1]),)
    if any(label in line for label in ('占格最多', '最高品质')):
        match = re.search(rf'价值(?:为|是|[:=])({MONEY})$', line)
        if match and (value := amount(match[1])) is not None:
            return (ParsedFact(Fact('all', '', 'known_item', value), _is_grouped_token(match[1]), match[1]),)
    return ()


def parse_fact_detail(raw: str) -> ParsedFact | None:
    """解析单条线索陈述句并记录数值是否带有千位分组或“万”单位。"""
    details = parse_fact_details(raw)
    return details[0] if details else None


def parse_fact(raw: str) -> Fact | None:
    detail = parse_fact_detail(raw)
    return detail.fact if detail is not None else None


def _item_candidates_for_cohort(
    item: 'BoardItem', cohort: tuple['Collectible', ...],
) -> tuple['Collectible', ...]:
    if item.outline_confirmed and item.cells is not None and item.width and item.height:
        dims = {(item.width, item.height), (item.height, item.width)}
        rows = tuple(
            row for row in cohort
            if (row.width, row.height) in dims
            and (item.grade is None or row.grade == item.grade)
            and (item.category is None or row.category == item.category)
        )
        if rows:
            return rows
    min_cells = len(item.visible_cells) if item.visible_cells else (item.cells or 1)
    return tuple(
        row for row in cohort
        if row.cells >= min_cells
        and (item.grade is None or row.grade == item.grade)
        and (item.category is None or row.category == item.category)
    )


def _board_cohort_bounds(
    fact: Fact, cohort: tuple['Collectible', ...], board: tuple['BoardItem', ...],
    facts: tuple[Fact, ...], min_price: int, max_price: int, min_density: int,
) -> tuple[int, int | None, int | None, int | None]:
    """结合盘面上已确认藏品，收紧总价/单件均价/每格均价的可行上下界。"""
    def is_confirmed(item: 'BoardItem') -> bool:
        if fact.scope == 'grade':
            return item.grade == fact.group
        if fact.scope == 'category':
            return item.category == fact.group
        if fact.scope == 'size':
            return item.outline_confirmed and item.cells == int(fact.group)
        return item.outline_confirmed and item.cells is not None

    def is_possible_ambiguous(item: 'BoardItem') -> bool:
        if is_confirmed(item):
            return False
        if fact.scope == 'grade' and item.grade is not None:
            return False
        if fact.scope == 'category' and item.category is not None:
            return False
        if fact.scope == 'size' and item.outline_confirmed and item.cells != int(fact.group):
            return False
        return bool(_item_candidates_for_cohort(item, cohort))

    confirmed = tuple(item for item in board if is_confirmed(item))
    if not confirmed:
        return min_price, None, None, None

    conf_min = 0
    conf_max = 0
    conf_cells = 0
    for item in confirmed:
        if item.exact_price is not None:
            conf_min += item.exact_price
            conf_max += item.exact_price
        else:
            cands = _item_candidates_for_cohort(item, cohort)
            conf_min += min((row.price for row in cands), default=min_price)
            conf_max += max((row.price for row in cands), default=max_price)
        conf_cells += item.cells or (len(item.visible_cells) if item.visible_cells else 1)

    amb_mins: list[int] = []
    amb_maxs: list[int] = []
    amb_pairs: list[tuple[int, int]] = []
    for item in board:
        if not is_possible_ambiguous(item):
            continue
        cands = _item_candidates_for_cohort(item, cohort)
        if not cands:
            continue
        if item.exact_price is not None:
            lo = hi = item.exact_price
        else:
            lo = min(row.price for row in cands)
            hi = max(row.price for row in cands)
        cells = item.cells or (len(item.visible_cells) if item.visible_cells else 1)
        amb_mins.append(lo)
        amb_maxs.append(hi)
        amb_pairs.append((lo, cells))

    used_cells = sum(item.cells or len(item.visible_cells) for item in board if item.cells or item.visible_cells)
    whole_cells = next((f.value for f in facts if f.scope == 'all' and f.metric == 'cells'), None)
    cap_cells = min(BOARD_CAPACITY, whole_cells) if whole_cells is not None else BOARD_CAPACITY
    rem_cells = max(0, cap_cells - used_cells)
    min_cohort_cell = max(1, min(row.cells for row in cohort))
    rem_unseen_cap = rem_cells // min_cohort_cell

    if any(f.scope == 'category' and f.group == fact.group and f.metric == 'complete' for f in facts) and fact.scope == 'category':
        rem_unseen_cap = 0
        rem_cells = 0
    if (whole_count := next((f.value for f in facts if f.scope == 'all' and f.metric == 'count'), None)) is not None:
        visible_items = sum(1 for item in board if item.cells is not None or item.visible_cells)
        rem_unseen_cap = min(rem_unseen_cap, max(0, whole_count - visible_items))

    if fact.metric == 'total':
        total_min = max(min_price, conf_min)
        total_max = conf_max + sum(amb_maxs) + rem_unseen_cap * max_price if rem_unseen_cap or amb_maxs else conf_max
        return total_min, total_max, None, None

    if fact.metric == 'per_item':
        # 用未确认格与剩余空间中最便宜的候选填充，给出不可突破的单件均价数学下界。
        extras_min = sorted([*amb_mins, *([min_price] * rem_unseen_cap)])
        num, den = conf_min, len(confirmed)
        run_min = num / den
        for p in extras_min:
            if p >= run_min:
                break
            num += p
            den += 1
            run_min = num / den
        max_mean: int | None = None
        if not amb_maxs and rem_unseen_cap == 0:
            max_mean = math.ceil(conf_max / len(confirmed)) + 1
        return max(min_price, math.floor(run_min) - 1), max_mean, None, None

    if fact.metric == 'per_cell' and conf_cells > 0:
        amb_sorted = sorted(amb_pairs, key=lambda pair: pair[0] / max(1, pair[1]))
        num_c, den_c = conf_min, conf_cells
        run_density = num_c / den_c
        for p, c in amb_sorted:
            if p / max(1, c) >= run_density:
                break
            num_c += p
            den_c += c
            run_density = num_c / den_c
        if rem_cells > 0 and min_density < run_density:
            run_density = (num_c + rem_cells * min_density) / (den_c + rem_cells)
        max_dens: int | None = None
        if not amb_pairs and rem_cells == 0:
            max_dens = math.ceil(conf_max / conf_cells) + 1
        return min_price, None, max(min_density, math.floor(run_density) - 1), max_dens

    return min_price, None, None, None


def validate_fact(fact: Fact, catalog: tuple['Collectible', ...],
                  board: tuple['BoardItem', ...] = (), facts: tuple[Fact, ...] = ()) -> str | None:
    """按图鉴上下限与已读盘面藏品约束校验线索数值，拒收千位拆断导致的异常读数。"""
    if fact.value < 0:
        return f'线索数值 {fact.value} 小于零'
    if not catalog or fact.metric in ('count', 'cells', 'complete', 'attrs_revealed', 'highest_grade'):
        return None
    if fact.metric == 'max_cells':
        return None if 1 <= fact.value <= BOARD_CAPACITY else f'最大占格 {fact.value} 超出盘面容量'

    def matches_scope(row: 'Collectible') -> bool:
        if fact.scope == 'grade':
            return row.grade == fact.group
        if fact.scope == 'category':
            return row.category == fact.group
        if fact.scope == 'size':
            return row.cells == int(fact.group)
        return True

    cohort = tuple(row for row in catalog if matches_scope(row))
    if not cohort:
        return '图鉴无匹配藏品'
    min_price = min(row.price for row in cohort)
    max_price = max(row.price for row in cohort)
    min_density = int(min(row.price / row.cells for row in cohort))
    max_density = math.ceil(max(row.price / row.cells for row in cohort))
    has_board_match = any(
        (fact.scope == 'grade' and item.grade == fact.group)
        or (fact.scope == 'category' and item.category == fact.group)
        or (fact.scope == 'size' and item.cells == int(fact.group))
        for item in board
    )
    if fact.metric in ('known_item', 'max_price'):
        if not min_price <= fact.value <= max_price:
            return f'{METRIC_NAMES[fact.metric]} {fact.value:,} 超出图鉴范围 {min_price:,}–{max_price:,}'
        return None
    board_min, board_max, dens_min, dens_max = _board_cohort_bounds(
        fact, cohort, board, facts, min_price, max_price, min_density,
    )
    if fact.metric == 'per_item':
        if fact.value == 0:
            return None if fact.scope != 'all' and not has_board_match else '均价为 0 与盘面矛盾'
        lower = max(min_price, board_min)
        upper = min(max_price, board_max) if board_max is not None else max_price
        if not min_price <= fact.value <= max_price:
            return f'单件均价 {fact.value:,} 超出图鉴范围 {min_price:,}–{max_price:,}'
        if fact.value < lower or fact.value > upper:
            return f'单件均价 {fact.value:,} 与已确认盘面矛盾（可行范围 {lower:,}–{upper:,}）'
        return None
    if fact.metric == 'per_cell':
        if fact.value == 0:
            return None if fact.scope != 'all' and not has_board_match else '每格均价为 0 与盘面矛盾'
        lower_d = max(min_density, dens_min or min_density)
        upper_d = min(max_density, dens_max) if dens_max is not None else max_density
        if not min_density <= fact.value <= max_density:
            return f'每格均价 {fact.value:,} 超出图鉴密度范围 {min_density:,}–{max_density:,}'
        if fact.value < lower_d or fact.value > upper_d:
            return f'每格均价 {fact.value:,} 与已确认盘面矛盾（可行范围 {lower_d:,}–{upper_d:,}）'
        return None
    if fact.metric == 'total':
        if fact.value == 0:
            return None if fact.scope != 'all' and not has_board_match else '整盒或已见类别总价值不应为 0'
        max_total = max_density * BOARD_CAPACITY
        lower_t = max(min_price, board_min)
        upper_t = min(max_total, board_max) if board_max is not None else max_total
        if fact.value < min_price or fact.value > max_total:
            return f'总价值 {fact.value:,} 超出合理范围 {min_price:,}–{max_total:,}'
        if fact.value < lower_t or fact.value > upper_t:
            return f'总价值 {fact.value:,} 与已确认盘面矛盾（可行范围 {lower_t:,}–{upper_t:,}）'
    return None


def assessed_clue(raw: str, facts: tuple[Fact, ...], visible_cells: int) -> tuple[int, str]:
    line = clean(raw).rstrip('。.!')
    whole = {fact.metric for fact in facts if fact.scope == 'all'}
    if ('total' in whole or {'count', 'per_item'} <= whole or {'cells', 'per_cell'} <= whole):
        return 0, '已有整盒价值'
    key = clue_scope(line)
    if parse_fact(raw) is not None:
        return 0, '卡面已显示结果'
    if re.search(r'已揭示.+?品类下全部藏品的', line):
        return 0, '该品类信息已揭示'
    if is_highest_grade_question(line):
        if any(fact.metric == 'highest_grade' for fact in facts):
            return 0, '最高品质已确认'
        return 3, '确认本场最高品质上限'
    if match_max_cells_clue(line) and any(fact.metric == 'max_cells' for fact in facts):
        return 0, '最大单件占格已确认'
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
    if '轮廓' in line and ('最高品质' in line or '最高价值' in line or 's级' in line or 'z级' in line):
        return 4, '定位高品质藏品'
    if key and key[0] == 'category' and '全部藏品' in line and '轮廓' in line and fields >= 2:
        return 4, '补齐该品类的藏品轮廓'
    if '轮廓' in line and fields >= 2:
        return (3 if visible_cells < 90 else 2), '补充藏品轮廓和属性'
    return clue_priority(line), '补充盘面信息'


def read_fact_details(words: list[Text], clue_panel: bool = False) -> tuple[ParsedFact, ...]:
    area = inside(words, 1080 if clue_panel else 1320, 165 if clue_panel else 235, 1810, 990 if clue_panel else 925)
    # 同一行先拼接再解析，防止带千位符或小数的金额被 OCR 拆成两段；长线索可折行到下一行。
    rows = join_lines(area, row_gap=10)
    parsed: list[ParsedFact] = []
    for idx, (row_y, row_x, row_text) in enumerate(rows):
        if (details := parse_fact_details(row_text)):
            parsed.extend(details)
            continue
        if not any(word in row_text for word in ('藏品', '已揭示', '已显示', '最高品质', '占格最多')):
            continue
        for next_y, next_x, next_text in rows[idx + 1:]:
            if next_y - row_y > 38:
                break
            if 10 < next_y - row_y <= 38 and abs(next_x - row_x) <= 225:
                if (details := parse_fact_details(row_text + next_text)):
                    parsed.extend(details)
                    break
    grouped_values = {
        (item.fact.scope, item.fact.group, item.fact.metric, item.fact.value)
        for item in parsed if item.grouped
    }
    resolved: dict[tuple[str, str, str, int], ParsedFact] = {}
    for item in parsed:
        f = item.fact
        key = (f.scope, f.group, f.metric, f.value)
        if not item.grouped and (f.scope, f.group, f.metric, f.value * 1000) in grouped_values:
            continue
        if key not in resolved or (item.grouped and not resolved[key].grouped):
            resolved[key] = item
    return tuple(resolved.values())


def read_facts(words: list[Text], clue_panel: bool = False) -> set[Fact]:
    return {item.fact for item in read_fact_details(words, clue_panel=clue_panel)}
