"""Paired replay of a frozen spatial candidate on later games, without changing installed assets."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon import spatial_price as sp
from tools.train_self_play import default_data_dir, score


def replay(frame, meta, model):
    base = frame['terminal_shadow']['aa57']
    with patch.object(sp, 'load', return_value=model):
        sp.cached_estimate.cache_clear()
        try:
            shadow = sp.shadow(frame['board'], frame['facts'], base,
                               frame.get('rival_highest_seen'), meta, frame.get('screen_sequence'))
            return sp.packed_trial(dict(frame, terminal_shadow=shadow), meta)
        finally:
            sp.cached_estimate.cache_clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--since', required=True)
    args = parser.parse_args()
    history = json.loads((args.folder/'report.json').read_bytes())['rows']
    if max(r['stamp'] for r in history) >= args.since:
        raise ValueError('training and test dates overlap')
    candidate = sp.prepare(json.loads((args.folder/'spatial_model.json').read_bytes()))
    groups = {}
    for path in sorted((args.data/'matches').glob('*.json')):
        if path.stem < args.since:
            continue
        d = json.loads(path.read_bytes())
        if not d['settlement']['reconciled']:
            continue
        frames = d['final_snapshots']
        active = next((s for s in reversed(frames) if (s.get('seconds') or 0) > 0
                       and (s.get('terminal_shadow') or {}).get('aa63')), None)
        for name, s in [('active', active), ('final', frames[-1])]:
            if not s or not (s.get('terminal_shadow') or {}).get('aa63'):
                continue
            meta = d['fact_display_precision']
            old = s['terminal_shadow']['aa63']
            if old != replay(s, meta, sp.load()):
                raise ValueError(f'baseline replay mismatch {path.stem} {name}')
            new = replay(s, meta, candidate) or old
            row = d['settlement']['blind_box_value'], old, new
            for suffix in ('all', 'early' if s['early_final'] else 'normal'):
                groups.setdefault(name+'_'+suffix, []).append(row)
    results = {}
    for key, values in groups.items():
        truth, old, new = np.array(values).T
        diff = abs(new/truth-1) - abs(old/truth-1)
        boot = np.random.default_rng(67).choice(diff, (5000, len(diff))).mean(1)
        results[key] = dict(previous=score(truth,old), candidate=score(truth,new),
                            delta_ci95=np.round(np.percentile(boot*100,[2.5,97.5]),3).tolist())
        print(key, results[key])
    (args.folder/'paired.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
