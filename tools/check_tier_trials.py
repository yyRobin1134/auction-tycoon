"""Score future recorded AA70 trials with skipped predictions retained as baseline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.tier_completion import load, position
from tools.data_paths import reconciled_settlements, default_data_dir
from tools.evaluate_completion import summarize


def pair(data, record, cutoff):
    if data.get('plugin_version') != '1.2.56':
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
    if trial and (trial.get('sequence') != frame.get('sequence') or trial.get('through') != cutoff
                  or trial.get('aa70_base') != base or not trial.get('aa70')):
        return 'mismatch'
    seen = {position(i) for i in frame['board']}
    prices = [i['price'] for i in record['items'] if position(i) not in seen]
    value = record['blind_box_value']
    return [value, base, trial.get('aa70', base), frame['round_no'] < 4,
            bool(trial), sum(prices)/value, any(p > 1e6 for p in prices)]


def check(root, cutoff):
    archive, _ = reconciled_settlements(root)
    skipped = Counter()
    rows = []
    for stamp, record in sorted((archive or {}).items()):
        if stamp <= cutoff:
            continue
        path = root/'matches'/(stamp+'.json')
        if not path.is_file():
            skipped['missing'] += 1
            continue
        row = pair(json.loads(path.read_bytes()), record, cutoff)
        if isinstance(row, str):
            skipped[row] += 1
        else:
            rows.append(row)
    return dict(through=cutoff, excluded=skipped, results=summarize(rows) if rows else {})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--data', type=Path, default=default_data_dir())
    print(json.dumps(check(cli.parse_args().data, load().through), indent=2))
