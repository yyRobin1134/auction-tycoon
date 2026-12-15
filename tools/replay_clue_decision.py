"""Replay the first actionable menu of each stage, without inventing counterfactual payoffs."""
from collections import Counter
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auction_tycoon.clue_decision import recommend
from auction_tycoon.clue_policy import select_clue_plan
from auction_tycoon.strategy import Clue
from auction_tycoon.board import BoardItem
from auction_tycoon.facts import Fact
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, summarize_distribution
from tools.data_paths import default_data_dir


def replay(data, catalog):
    seen = set()
    for event in data['clue_events']:
        state = event.get('decision_state')
        key = event['round_no'],event['phase']
        if (key in seen or not state or not state['eligible_slots']
                or state['tracked_slot'] is not None or key[1] not in ('buy','clue')):
            continue
        seen.add(key)
        clues = tuple(Clue(c['slot'],c['text'],c['price'],(0,0),c.get('highest'))
                      for c in event['cards'] if c.get('price') and c['status']=='available')
        eligible = tuple(c for c in clues if c.slot in state['eligible_slots'])
        if not eligible:
            continue
        board = tuple(BoardItem(**dict({k:v for k,v in j.items() if k in BoardItem.__dataclass_fields__},
                              visible_cells=tuple(map(tuple,j['visible_cells'])))) for j in state['board'])
        facts = tuple(Fact(**j) for j in state['facts'])
        dist = simulate_board_scenarios(board,facts,catalog)
        budget = data['limits']['clue_budget']
        plan = select_clue_plan(clues,eligible,dist.cells,board,facts,summarize_distribution(dist),dist,
                                catalog,state['remaining'],budget,round_no=key[0],phase=key[1],
                                revealed_hv_fields=frozenset(state['revealed_hv_fields']),
                                decision_cost=state['decision_cost'],profit_floor=data['limits']['profit'],
                                bid_ceiling=state['bid_ceiling'],bid_balance=state['bid_balance'])
        result = recommend(clues,board,facts,*key,state['remaining'],budget,plan,eligible)
        chosen = plan.chosen.slot if plan.chosen else None
        if result and result['guarded_slot'] != chosen:
            candidate = next(c for c in eligible if c.slot==result['guarded_slot'])
            assert plan.chosen and candidate.price<=plan.chosen.price and candidate.price<=state['remaining']
        yield dict(round=key[0],phase=key[1],sequence=event['sequence'],baseline=chosen,model=result)


if __name__=='__main__':
    catalog = load_catalog()
    events = []
    counts = Counter()
    for path in sorted((default_data_dir()/'matches').glob('*.json')):
        if '20261214_233125'<=path.stem<='20261215_042856':
            counts['games'] += 1
            for event in replay(json.loads(path.read_bytes()),catalog):
                counts['decisions'] += 1
                events.append(dict(stamp=path.stem,**event))
                result = event['model']
                if result and result['comparable']:
                    counts['covered'] += 1
                    if event['baseline'] != result['slot']:
                        counts['different'] += 1
                    if event['baseline'] != result['guarded_slot']:
                        counts['guarded_switch'] += 1
    print(counts)
    Path('dist/clue_replay.json').write_text(json.dumps(events,indent=2),encoding='utf8')
