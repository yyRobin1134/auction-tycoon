"""Chronological comparison. Generate extra training boards only inside the older split."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.hidden_tail import infer
from auction_tycoon.spatial_price import packed_trial
from auction_tycoon.tier_completion import Completion, estimate, position
from tools.complete_tier import Pools
from tools.tier_layouts import simulate_layouts
from tools.train_hidden_tail import train, read, default_data_dir


def summarize(data):
    y, base, candidate, early, applied, fraction, costly = np.array(data).T
    result = {}
    for label, m in [('all', y > 0), ('early', early == 1), ('normal', early == 0)]:
        if not m.any():
            continue
        before = 100*abs(base[m]/y[m]-1)
        after = 100*abs(candidate[m]/y[m]-1)
        delta = np.random.default_rng(70).choice(after-before, (5000, len(after))).mean(1)
        result[label] = dict(n=len(after), applied=int(applied[m].sum()), old=round(float(before.mean()), 3),
                             new=round(float(after.mean()), 3), within10=int(sum(after <= 10)),
                             old_within10=int(sum(before <= 10)), delta_ci95=np.percentile(delta, [2.5, 97.5]).round(3).tolist(),
                             hidden_share=round(float(fraction[m].mean()), 4), hidden_over_1m=int(costly[m].sum()))
    return result


def run(model, base, rows, samples, seed):
    data = []
    runtimes = []
    for t in rows:
        if t['stamp'] <= max(model.through, str(base['trained_through'])):
            raise ValueError('overlap')
        f = t['f']
        shadow = f.get('terminal_shadow') or {}
        value = shadow.get('aa63') or packed_trial(f, t['meta'])
        if not value:
            raise ValueError('missing AA63')
        frame = dict(f, terminal_shadow=dict(shadow, aa63=value))
        original = infer(base, frame).get('aa68', value)
        frame['terminal_shadow']['aa68'] = original
        start = time.perf_counter()
        trial = estimate(model, frame, samples, seed)
        runtimes.append(time.perf_counter()-start)
        # Diagnostics only, after the prediction is immutable.
        seen = {position(i) for i in f['board']}
        hidden = [i['price'] for i in t['items'] if position(i) not in seen]
        data.append([t['actual'], original, trial.get('aa70', original), t['rounds'] < 4,
                     bool(trial), sum(hidden)/t['actual'], any(p > 1e6 for p in hidden)])
    report = summarize(data)
    report['runtime_ms_p50_p95'] = np.round(np.percentile(runtimes, [50, 95])*1000, 1).tolist()
    return report, data


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--start', type=int, default=289)
    cli.add_argument('--stop', type=int)
    cli.add_argument('--samples', type=int, default=4096)
    cli.add_argument('--seed', type=int, default=710)
    cli.add_argument('--extra', type=int, default=0)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path, default=Path('dist/tier70/final'))
    args = cli.parse_args()
    records = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    records = sorted(records, key=lambda t: t['stamp'])[:args.stop]
    if len({t['stamp'] for t in records}) != len(records) or not 0 < args.start <= len(records):
        raise ValueError('invalid chronology')
    earlier, later = records[:args.start], records[args.start:]
    args.out.mkdir(parents=True, exist_ok=True)
    pool = Pools(earlier, simulate_layouts(earlier, args.extra, 70) if args.extra else ())
    path = args.out/'tier_completion.npz'
    pool.save(path)
    if later:
        with np.load(path, allow_pickle=False) as saved:
            model = Completion(saved)
        if args.base:
            with np.load(args.base, allow_pickle=False) as saved:
                base = dict(saved)
        else:
            base = train(earlier)
        result, data = run(model, base, later, args.samples, args.seed)
        result.update(through=model.through, extra=args.extra, samples=args.samples, seed=args.seed)
        (args.out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        np.save(args.out/'pairs.npy', data)
        print(result, flush=True)
