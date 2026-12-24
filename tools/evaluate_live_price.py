"""Replay the last positive snapshot before our first submit or the end of bidding."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.board_balance import BoardBalance
from auction_tycoon.hidden_tail import infer
from auction_tycoon.live_price import LiveBook, eligible, guarded_cap, layout_key
from auction_tycoon.spatial_price import packed_trial
from auction_tycoon.tier_completion import Completion
from tools.train_board_balance import load_models
from tools.train_hidden_tail import default_data_dir, live_card, train


def elapsed(a, b):
    def clock(t):
        return datetime.strptime(t['at'], '%H:%M:%S.%f')
    return (clock(b)-clock(a)).total_seconds() % 86400


def check(rows, path, root):
    placement, sequence = load_models(path)
    with np.load(path/'board_balance.npz', allow_pickle=False) as saved:
        balance = BoardBalance(placement, sequence, saved)
    with np.load(path/'tier_completion.npz', allow_pickle=False) as saved:
        old = Completion(saved)
    split = next(j for j, t in enumerate(rows) if t['stamp'] == balance.through)+1
    pairs = np.load(path/'pairs.npy', allow_pickle=False)
    history = rows[:split]
    base_model = train(history)
    # The original AA71 did not have the placement head.
    with np.load(path/'pooled_tier.npz', allow_pickle=False) as saved:
        models = (old, Completion(saved), placement, balance)
    for j, (row, pair) in enumerate(zip(rows[split:split+len(pairs)], pairs, strict=True)):
        if row['stamp'] <= balance.through or row['actual'] != pair[0]:
            raise ValueError('replay overlap or misalignment')
        data = json.loads((root/'matches'/(row['stamp']+'.json')).read_bytes())
        frames = [f for f in data['final_snapshots'] if (f.get('seconds') or 0) > 0
                  and f.get('own_clicks_before') == 0]
        if not frames:
            raise ValueError('no pre-submit snapshot '+row['stamp'])
        f = frames[-1]
        meta = data.get('fact_display_precision') or {}
        z = live_card(data.get('clue_events', ()), f)
        frame = dict(f, z_card_offered=z)
        hud = f['hud']['prediction']
        result = None
        prepare = score = 0.
        if eligible(frame):
            shadow = f.get('terminal_shadow') or {}
            anchor = shadow.get('aa63') or packed_trial(frame, meta)
            trial = dict(frame, terminal_shadow=dict(shadow, aa63=anchor))
            base = infer(base_model, trial).get('aa68', anchor)
            # Replay the time since the last board change, including reveals
            # from the early-final clue. A one-second warm-up is conservative.
            first = frame
            key = layout_key(frame, meta)
            for earlier in reversed(frames[:-1]):
                candidate = dict(earlier, z_card_offered=z)
                if not eligible(candidate) or layout_key(candidate, meta) != key:
                    break
                first = earlier
            if first['seconds'] > 2 and elapsed(first, frame) >= 1.:
                start = perf_counter()
                try:
                    book = LiveBook(frame, meta, models)
                except KeyError as exc:
                    if exc.args != ('fixed',):
                        raise
                else:
                    ready = perf_counter()
                    prepare = ready-start
                    result = book.predict(base, f.get('rival_highest_seen'))
                    score = perf_counter()-ready
                    if prepare > elapsed(first, frame):
                        result = None
        value = result['aa74'] if result else hud
        if not hud:
            raise ValueError('missing logged prediction')
        cap = f.get('cap')
        limit = guarded_cap(cap, value if result else None, f['spend'])
        if limit is not None and limit > cap:
            raise ValueError('raised risk limit')
        bids = data.get('our_bids') or []
        stopped = bool(limit != cap and bids and limit < bids[0]['amount'] <= cap)
        yield dict(stamp=row['stamp'], stage=f['round_no'], actual=row['actual'], old=hud, live=value,
                   used=bool(result), bid=bool(data.get('our_bids')), tightened=limit != cap,
                   veto=stopped,
                   prepare=prepare, score=score, seconds=f['seconds'])


def summarize(results):
    if len({r['stamp'] for r in results}) != len(results):
        raise ValueError('duplicate game')
    for selector in ('all', 'bid', 2, 3, 4):
        subset = [r for r in results if selector == 'all' or (selector == 'bid' and r['bid'])
                  or selector == r['stage']]
        if not subset:
            continue
        e = np.array([[100*abs(r[k]/r['actual']-1) for k in ('old', 'live')] for r in subset])
        print(selector, len(subset), 'applied', sum(r['used'] for r in subset), 'MAPE', e.mean(0).round(3),
              'over20', (e > 20).sum(0), 'within10', (e <= 10).sum(0),
              'lowered cap', sum(r['tightened'] for r in subset), 'veto', sum(r['veto'] for r in subset))
    timing = np.array([[r['prepare'],r['score']] for r in results if r['prepare']])
    if len(timing):
        print('p50/p95 (ms), prepare / price', np.round(np.percentile(timing, [50, 95], axis=0)*1000, 2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--data', type=Path, default=default_data_dir())
    cli.add_argument('--out', type=Path)
    cli.add_argument('paths', nargs='+', type=Path)
    args = cli.parse_args()
    rows = sorted(json.loads(args.cache.read_bytes()), key=lambda r: r['stamp'])
    results = [v for path in args.paths for v in check(rows, path, args.data)]
    summarize(results)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding='utf8')
