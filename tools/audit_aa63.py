"""Replay AA63 against AA61. Run audit_packed.py and packed_rollouts.py first."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.spatial_price import packed_trial, load
from tools.audit_packed import read, default_data_dir
from tools.audit_layout_price import dataset


def paired(frame, meta):
    return [frame['terminal_shadow']['aa61'], packed_trial(frame, meta)]


def main():
    data = np.load('dist/packed.npz')
    u = np.load('dist/rollouts.npy')
    rows, frames, base = read()
    x, y, b, q, bounds = [data[k] for k in ('x', 'y', 'b', 'q', 'bounds')]
    np.testing.assert_allclose(b, base[50:])
    np.testing.assert_allclose(y, [r['actual']/1e6 for r in rows[50:]])
    z = dataset(rows[:217], frames[:217], load()['history'])
    predictions = []
    for i in range(50, 217):
        frame = frames[i]
        trial = dict(frame.get('terminal_shadow') or {}, aa61=round(base[i]*1e6),
                     aa60_sim=round(z[i, 2]*1e6))
        replay = dict(frame, terminal_shadow=trial)
        replay.setdefault('round_no', rows[i]['rounds'])
        predictions.append(packed_trial(replay, frame['metadata']))
    active, before, detail = [], [], []
    root = default_data_dir()
    for i, row in enumerate(rows[217:], 1):
        match = json.loads((root/'matches'/(row['stamp']+'.json')).read_bytes())
        meta = match['fact_display_precision']
        snapshots = match['final_snapshots']
        final = snapshots[-1]
        live = next(j for j in reversed(snapshots) if (j['seconds'] or 0) > 0
                    and (j['terminal_shadow'] or {}).get('aa61'))
        last = paired(final, meta)
        predictions.append(last[1])
        active.append(paired(live, meta))
        pre = None
        if match['our_bids']:
            pre = next(j for j in reversed(snapshots) if j['own_clicks_before'] == 0)
            if (pre.get('terminal_shadow') or {}).get('aa61'):
                before.append([row['actual'], *paired(pre, meta)])
        detail.append(dict(index=i, stamp=row['stamp'], actual=row['actual'], final=last,
                           active=active[-1], round=live['round_no'],
                           reconciled=match['settlement']['reconciled']))
    a = np.array(predictions)/1e6
    # Simulation calibration uses only the earlier 167 games.
    raw = u[:, 0]+(u[:, 6]-u[:, 0])/(1+np.exp(-x[:, 22]))
    scale = np.nanmedian(y[:167]/raw[:167])
    proxy = np.where(np.isfinite(raw), raw*scale, b)
    roll = np.clip(b+.3*(np.median([b, q, proxy], axis=0)-b), *bounds.T)
    report = {}
    def compare(name, target, *models):
        report[name] = [len(target), *[round(float(np.mean(abs(p/target-1))*100), 4)
                                       for p in models]]
    compare('all', y, b, a)
    compare('previous', y[:167], b[:167], a[:167])
    compare('latest', y[167:], b[167:], a[167:], roll[167:])
    compare('last37', y[-37:], b[-37:], a[-37:], roll[-37:])
    strict = np.array([j['reconciled'] for j in detail], dtype=bool)
    compare('reconciled', y[167:][strict], b[167:][strict], a[167:][strict])
    compare('active', y[167:], *np.array(active).T/1e6)
    compare('before_bid', *np.array(before).T)
    for stage in (2, 3, 4):
        mask = np.array([j['round']==stage for j in detail])
        compare('round'+str(stage), y[167:][mask], b[167:][mask], a[167:][mask])
    print(report)
    Path('dist/aa63.json').write_text(json.dumps(dict(columns=['n','aa61','aa63','optional_rollout'],
        metrics=report, games=detail), indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
