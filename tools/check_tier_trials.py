"""Pair local trial predictions with later settlements. Retain skipped frames at baseline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.tier_completion import load, load_placement, load_pooled, position
from auction_tycoon.sequence_price import load_sequence
from auction_tycoon.board_balance import load_balance
from tools.data_paths import reconciled_settlements, default_data_dir
from tools.evaluate_completion import summarize, tail_errors


def pair(data, record, cutoff, *, pooled=False, old_cutoff=None, placement=False, sequence=False, balance=False):
    sequence = sequence or balance
    placement = placement or sequence
    version = ('1.2.60' if balance else '1.2.59' if sequence else '1.2.58' if placement
               else '1.2.57' if pooled else '1.2.56')
    if data.get('plugin_version') != version:
        return 'other_version'
    frame = next((f for f in reversed(data.get('final_snapshots') or [])
                  if (f.get('seconds') or 0) > 0), None)
    if not frame:
        return 'no_live_frame'
    shadow = frame.get('terminal_shadow') or {}
    base = shadow.get('aa68') or shadow.get('aa63')
    if not base:
        return 'no_baseline'
    trial = data.get('tier_trial') or {}
    if trial.get('aa70') and (trial.get('sequence') != frame.get('sequence')
                             or trial.get('through') != (old_cutoff or cutoff)
                             or trial.get('aa70_base') != base):
        return 'mismatch'
    target = 'aa70'
    if pooled or placement:
        base = trial.get('aa70') or base
        trial = trial.get('pooled') or {}
        target = 'aa71'
        if trial and (trial.get('sequence') != frame.get('sequence') or trial.get('through') != cutoff
                      or trial.get('aa71_base') != base or not trial.get(target)):
            return 'mismatch'
        if placement:
            pooled_trial = trial
            base = trial.get('aa71') or base
            candidate = (data.get('tier_trial') or {}).get('placement') or {}
            target = 'aa72'
            if candidate and (not trial or frame.get('round_no') not in (2, 3)
                              or candidate.get('sequence') != frame.get('sequence')
                              or candidate.get('through') != cutoff or candidate.get('aa72_base') != base
                              or not candidate.get(target)):
                return 'mismatch'
            trial = candidate
            if sequence:
                base = trial.get('aa72') or base
                candidate = (data.get('tier_trial') or {}).get('sequence_price') or {}
                target = 'aa73'
                if candidate and (not trial or candidate.get('sequence') != frame.get('sequence')
                                  or candidate.get('through') != cutoff or candidate.get('aa73_base') != base
                                  or candidate.get('samples') != trial.get('samples') or not candidate.get(target)):
                    return 'mismatch'
                trial = candidate
                if balance:
                    base = trial.get('aa73') or base
                    stage = frame['round_no']
                    previous = pooled_trial if stage == 4 else trial
                    candidate = (data.get('tier_trial') or {}).get('board_balance') or {}
                    target = 'aa74'
                    if candidate and (not previous or stage not in (2, 3, 4)
                                      or candidate.get('round_no') != stage
                                      or candidate.get('sequence') != frame.get('sequence')
                                      or candidate.get('through') != cutoff or candidate.get('aa74_base') != base
                                      or candidate.get('samples') != previous.get('samples')
                                      or not candidate.get(target)):
                        return 'mismatch'
                    trial = candidate
    seen = {position(i) for i in frame['board']}
    prices = [i['price'] for i in record['items'] if position(i) not in seen]
    value = record['blind_box_value']
    return [value, base, trial.get(target) or base, frame['round_no'] < 4,
            bool(trial.get(target)), sum(prices)/value, any(p > 1e6 for p in prices)]


def check(root, cutoff, *, pooled=False, old_cutoff=None, placement=False, sequence=False, balance=False):
    archive, _ = reconciled_settlements(root)
    skipped = Counter()
    rows = []
    tails = []
    rounds = {2: [], 3: [], 4: []}
    risks = []
    for stamp, record in sorted((archive or {}).items()):
        if stamp <= max(cutoff, old_cutoff or ''):
            continue
        path = root/'matches'/(stamp+'.json')
        if not path.is_file():
            skipped['missing'] += 1
            continue
        data = json.loads(path.read_bytes())
        row = pair(data, record, cutoff, pooled=pooled, old_cutoff=old_cutoff, placement=placement,
                   sequence=sequence, balance=balance)
        if isinstance(row, str):
            skipped[row] += 1
        else:
            rows.append(row)
            if balance:
                stage = next(f['round_no'] for f in reversed(data['final_snapshots']) if (f.get('seconds') or 0) > 0)
                if stage in rounds:
                    rounds[stage].append(row)
                if stage == 2 and row[4]:
                    risk = data['tier_trial']['board_balance'].get('p_hidden_over_1m')
                    if type(risk) in (float, int) and 0 <= risk <= 1:
                        risks.append((risk, row[6]))
            if sequence and not balance and row[4]:
                diagnostic = tail_errors(data['tier_trial']['sequence_price'], record)
                if diagnostic:
                    tails.append(diagnostic)
    report = dict(through=cutoff, comparison='AA73 to AA74' if balance else 'AA72 to AA73' if sequence else 'AA71 to AA72' if placement
                  else 'AA70 to AA71' if pooled else 'AA68 to AA70',
                  excluded=skipped, results=summarize(rows) if rows else {})
    for stage, group in rounds.items():
        if group:
            report['results'][f'round_{stage}'] = summarize(group)['all']
    if risks:
        n = len(risks)
        report['round_2_hidden_over_1m'] = dict(
            n=n, expected=sum(p for p, _ in risks)/n, observed=sum(y for _, y in risks)/n,
            brier=sum((p-y)**2 for p, y in risks)/n)
    if tails:
        before, after = [sum(values)/len(values) for values in zip(*tails)]
        report['low_tail_brier'] = dict(n=len(tails), before=before, after=after)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--data', type=Path, default=default_data_dir())
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument('--pooled', action='store_true')
    choice.add_argument('--placement', action='store_true')
    choice.add_argument('--sequence', action='store_true')
    choice.add_argument('--balance', action='store_true')
    args = cli.parse_args()
    model = (load_balance() if args.balance else load_sequence() if args.sequence else
             load_placement() if args.placement else load_pooled() if args.pooled else load())
    print(json.dumps(check(args.data, model.through, pooled=args.pooled, old_cutoff=load().through,
                           placement=args.placement, sequence=args.sequence, balance=args.balance), indent=2))
