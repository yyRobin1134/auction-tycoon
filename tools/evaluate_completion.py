"""Chronological comparison. Generate extra training boards only inside the older split."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.hidden_tail import infer
from auction_tycoon.board_balance import offered_z
from auction_tycoon.spatial_price import packed_trial
from auction_tycoon.tier_completion import (
    Completion, estimate, estimate_placement, estimate_pooled, position, with_placement,
)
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
                             old_within10=int(sum(before <= 10)), old_over20=int(sum(before > 20)),
                             over20=int(sum(after > 20)), delta_ci95=np.percentile(delta, [2.5, 97.5]).round(3).tolist(),
                             hidden_share=round(float(fraction[m].mean()), 4), hidden_over_1m=int(costly[m].sum()))
    return result


def tail_errors(trial, record):
    """Inspect settlement only after producing the pre-settlement forecast."""
    items = sorted(record['items'], key=position)
    if len(items) < 4 or any(i.get('ambiguous') or not i.get('grade') for i in items[-4:]):
        return None
    hit = all(i['grade'] in ('C', 'B') for i in items[-4:])
    p, q = trial.get('p_low_tail_base'), trial.get('p_low_tail')
    if not all(type(value) in (int, float) and 0 <= value <= 1 for value in (p, q)):
        return None
    return ((p-hit)**2, (q-hit)**2)


def card_available(record):
    """Legacy caches contain only timed, available menu cards frozen before the final."""
    frame = record['f']
    if 'z_card_offered' in frame:
        return frame['z_card_offered'] is True
    events = [dict(round_no=stage, phase=phase,
                   cards=[dict(text=title, price=cost, status='available') for title, cost in cards])
              for stage, phase, cards in record.get('menu', ())]
    return offered_z(events, frame.get('round_no') or 0)


def run(model, base, rows, samples, seed, pooled=None, placement=None, sequence=None, balance=None):
    if balance is not None and (sequence is None or sequence.through != balance.through):
        raise ValueError('invalid board calibration cutoff')
    if sequence is not None and (placement is None or placement.through != sequence.through):
        raise ValueError('invalid sequence cutoff')
    if placement is not None and (pooled is None or placement.through != pooled.through):
        raise ValueError('invalid placement cutoff')
    data = []
    runtimes = []
    tails = []
    for t in rows:
        if t['stamp'] <= max(model.through, str(base['trained_through']), pooled.through if pooled else ''):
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
        if pooled is None:
            prediction = trial.get('aa70', original)
        else:
            original = trial.get('aa70', original)
            trial = estimate_pooled(pooled, frame, trial, t['meta'], samples, seed)
            pooled_trial = trial
            prediction = trial.get('aa71', original)
            if placement is not None:
                original = prediction
                simulation = {} if sequence is not None else None
                trial = estimate_placement(placement, frame, trial, t['meta'], samples, seed,
                                           simulation=simulation)
                prediction = trial.get('aa72', original)
                if sequence is not None:
                    original = prediction
                    trial = sequence.estimate(trial, simulation)
                    prediction = trial.get('aa73', original)
                    if balance is not None:
                        original = prediction
                        if frame['round_no'] == 4 and pooled_trial:
                            sampled = estimate(placement, dict(frame, fact_display_precision=t['meta']),
                                               samples, seed, simulation=simulation)
                            trial = pooled_trial if sampled else {}
                        trial = balance.estimate(trial, simulation, dict(frame, z_card_offered=card_available(t)))
                        prediction = trial.get('aa74', original)
        runtimes.append(time.perf_counter()-start)
        # Diagnostics only, after the prediction is immutable.
        if sequence is not None and balance is None and trial:
            diagnostic = tail_errors(trial, t)
            if diagnostic:
                tails.append(diagnostic)
        seen = {position(i) for i in f['board']}
        hidden = [i['price'] for i in t['items'] if position(i) not in seen]
        data.append([t['actual'], original, prediction, t['rounds'] < 4,
                     bool(trial), sum(hidden)/t['actual'], any(p > 1e6 for p in hidden)])
    report = summarize(data)
    for stage in (2, 3, 4):
        group = [d for d, t in zip(data, rows) if t['rounds'] == stage]
        if group:
            report[f'round_{stage}'] = summarize(group)['all']
    if tails:
        before, after = np.mean(tails, axis=0).tolist()
        report['low_tail_brier'] = dict(n=len(tails), before=before, after=after)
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
    cli.add_argument('--pooled', action='store_true', help='compare AA71 against AA70 on the same live frames')
    cli.add_argument('--placement', action='store_true', help='compare AA72 against AA71 on all frames')
    cli.add_argument('--sequence', action='store_true', help='compare AA73 against AA72 on all frames')
    cli.add_argument('--balance', action='store_true', help='compare AA74 against AA73 on all frames')
    cli.add_argument('--balance-weights', type=Path, help='reuse the calibration fitted at this cutoff')
    cli.add_argument('--extra-placement-logs', type=Path,
                     help='offline transfer test only, using verified older Wuwang777 layouts')
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path, default=Path('dist/tier70/final'))
    args = cli.parse_args()
    if args.balance_weights and not args.balance:
        cli.error('--balance-weights requires --balance')
    if args.balance:
        args.sequence = True
    if args.sequence:
        args.placement = True
    if args.extra_placement_logs and not args.placement:
        cli.error('--extra-placement-logs requires --placement')
    records = json.loads(args.cache.read_bytes()) if args.cache else list(read(default_data_dir()))
    records = sorted(records, key=lambda t: t['stamp'])[:args.stop]
    if len({t['stamp'] for t in records}) != len(records) or not 0 < args.start <= len(records):
        raise ValueError('invalid chronology')
    earlier, later = records[:args.start], records[args.start:]
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.pooled or args.placement) and args.extra:
        cli.error('pooled comparison requires the original AA70 baseline')
    pooled = placement = sequence = balance = None
    if args.pooled or args.placement:
        from tools.train_pooled_tier import train as train_pooled
        train_pooled(earlier).save(args.out/'pooled_tier.npz')
        with np.load(args.out/'pooled_tier.npz', allow_pickle=False) as saved:
            pooled = Completion(saved)
        if args.placement:
            from tools.train_placement import build
            training = earlier
            if args.extra_placement_logs:
                from tools.audit_public_replays import audit, read_logs
                public, _ = audit(read_logs(args.extra_placement_logs), records)
                additional = [t for t in public if t['items'] and t['stamp'] < pooled.through]
                if not additional:
                    cli.error('no qualifying public layouts before the training cutoff')
                training = earlier + additional
            params, diagnostics = build(pooled, training, later)
            diagnostics['additional_layouts'] = len(training)-len(earlier)
            if not args.extra_placement_logs:
                np.savez_compressed(args.out/'placement.npz', **params)
            placement = with_placement(pooled, params)
            print(diagnostics, flush=True)
            if args.sequence:
                from auction_tycoon.sequence_price import SequencePrice
                from tools.train_sequence_price import fit, likelihood
                parameters = fit(pooled, earlier)
                np.savez_compressed(args.out/'sequence_price.npz', **parameters)
                sequence = SequencePrice(pooled, parameters)
                if args.balance:
                    from auction_tycoon.board_balance import BoardBalance
                    from tools.train_board_balance import fit as fit_balance
                    if args.balance_weights:
                        with np.load(args.balance_weights, allow_pickle=False) as archive:
                            calibrated = dict(archive)
                    else:
                        calibrated = fit_balance(placement, sequence, earlier)
                    balance = BoardBalance(placement, sequence, calibrated)
                    np.savez_compressed(args.out/'board_balance.npz', **calibrated)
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
        result, data = run(model, base, later, args.samples, args.seed, pooled, placement, sequence, balance)
        if sequence is not None:
            result['item_likelihood'] = likelihood(pooled, parameters, later)
        if placement is not None:
            result['placement'] = diagnostics
        result.update(through=model.through, extra=args.extra, samples=args.samples, seed=args.seed,
                      comparison='AA73 to AA74' if balance else 'AA72 to AA73' if sequence else 'AA71 to AA72' if placement
                      else 'AA70 to AA71' if pooled else 'AA68 to AA70')
        (args.out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        np.save(args.out/'pairs.npy', data)
        print(result, flush=True)
