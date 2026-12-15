"""Paired trial forecasts on recorded boards, one observation per game and phase."""
from pathlib import Path
import json
import sys
import argparse
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import coordinates, tail_trial
from tools.train_self_play import default_data_dir, groups, observed, score
from tools.data_paths import reconciled_settlements


def evaluate_frame(f):
    t = f.get('terminal_shadow') or {}
    if not t.get('aa57'):
        return None
    base = t.get('aa60') or t['aa57']
    trial = t.get('aa61')
    if not trial:
        trial = base
        q = f.get('rival_highest_seen')
        if t.get('aa60') and q and t.get('aa60_sim') and not t.get('aa60_cell_bounds'):
            sim = t['aa60_sim'] / 1e6
            tail = coordinates(f['board'], base, q, sim)[3]
            trial = tail_trial(f['board'], base, q, sim, tail)
    return t['aa57'], base, trial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--start', default='20261214_163637')
    args = parser.parse_args()
    records, _ = reconciled_settlements(args.data)
    pairs = {'terminal': [], 'before_bid': []}
    for stamp, settled in sorted(records.items()):
        path = args.data / 'matches' / (stamp + '.json')
        if stamp < args.start or not path.is_file():
            continue
        row = json.loads(path.read_bytes())
        frames = row.get('final_snapshots')
        if not frames:
            continue
        before = next((f for f in reversed(frames) if f.get('own_clicks_before') == 0), None)
        for group, f in [('terminal', frames[-1]), ('before_bid', before if row.get('our_bids') else None)]:
            if f and (values := evaluate_frame(f)):
                pairs[group].append((observed(f['board'], f['facts']), settled['blind_box_value'], values))
    for group, items in pairs.items():
        if not items:
            continue
        x, y, values = map(np.asarray, zip(*items))
        for level, mask in groups(x).items():
            if mask.any():
                print(group, level, dict(zip(('aa57', 'aa60', 'aa61'),
                                            [score(y[mask], p[mask]) for p in values.T])))


if __name__ == '__main__':
    main()
