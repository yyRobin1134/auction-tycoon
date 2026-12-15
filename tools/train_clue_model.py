"""Train and time-split a current-offer model without attributing unobserved clue effects."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.clue_model import features, probability
from tools.data_paths import default_data_dir, reconciled_settlements


def examples(data, *, with_context=False):
    for a in data.get('clue_actions', []):
        if (a.get('phase') == 'clue' and a.get('status') in ('won', 'lost', 'superseded')
                and a.get('round_no') in (1, 2, 3, 4) and a.get('title') and 0 < (a.get('offer') or 0) <= 100000):
            prefix = (a['title'], a['offer'], a['round_no'])
            outcome = int(a['status'] == 'won')
            if not with_context:
                yield (*prefix, outcome)
                continue
            # Match the exact decision, never a later board or settlement.
            seq = a.get('candidate_event_sequence')
            for event in reversed(data.get('clue_events', [])):
                if seq is not None and event.get('sequence') != seq:
                    continue
                if (event['at'] > a['at'] or event['phase'] != 'clue'
                        or event['round_no'] != a['round_no'] or event['selected_slot'] != a['slot']):
                    continue
                cards = event['cards']
                card = next((c for c in cards if c['slot'] == a['slot'] and c['text'] == a['title']
                             and c['price'] == a['offer']), None)
                if card is None:
                    continue
                highest = card.get('highest') or 0
                if 0 <= highest < a['offer']:
                    others = sum(bool(c.get('highest')) for c in cards if c['slot'] != a['slot'])
                    yield (*prefix, highest, others, outcome)
                break


def fit(rows, *, context=True):
    x = np.array([features(*r[:-1]) for r in rows])
    if not context:
        x[:, -3:] = 0
    y = np.array([r[-1] for r in rows])
    if len(set(y)) != 2:
        raise ValueError('both won and outbid offers required')
    mean = x.mean(0)
    x = np.column_stack((np.ones(len(x)), x - mean))
    reg = np.diag([0] + [5.] * len(mean))
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -20, 20)))
        step = np.linalg.solve((x.T * (p * (1-p))) @ x + reg, x.T @ (p-y) + reg @ w)
        w -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return dict(offset=float(w[0] - mean @ w[1:]), weights=w[1:].tolist(), n=len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=default_data_dir())
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cutoff', default='20261214_163637')
    args = parser.parse_args()
    archive, _ = reconciled_settlements(args.data)
    train, test = [], []
    for stamp in sorted(archive):
        path = args.data / 'matches' / (stamp + '.json')
        if path.exists():
            (train if stamp < args.cutoff else test).extend(examples(json.loads(path.read_bytes()), with_context=True))
    model = fit(train)
    if not test:
        raise ValueError('no validation offers')
    pred = np.array([probability(model, *r[:-1]) for r in test])
    previous = fit(train, context=False)
    prev_pred = np.array([probability(previous, *r[:-1]) for r in test])
    truth = np.array([r[-1] for r in test])
    prior_brier = np.mean((truth - prev_pred)**2)
    freq = np.mean([r[-1] for r in train])
    baseline = np.mean((truth - freq)**2)
    brier = np.mean((truth - pred)**2)
    print('train', len(train), 'test', len(test), 'wins', truth.sum(), 'frequency', freq,
          'baseline', baseline, 'previous', prior_brier, 'model', brier)
    if brier < min(baseline, prior_brier):
        args.out.write_text(json.dumps(model, indent=2) + '\n', encoding='utf8')
    else:
        raise SystemExit('Validation did not improve over both baselines. No model exported.')


if __name__ == '__main__':
    main()
