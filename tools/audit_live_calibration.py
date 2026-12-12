"""Evaluate one HUD estimate per match at two distinct decision times."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.terminal_shadow import AA50_CUTOFF, calibrated_shadow
from tools.data_paths import default_data_dir


def paired(match, frame):
    seq = frame.get('hud_origin_sequence')
    if not seq or seq > len(match.get('hud_origins', [])):
        return False
    origin = match['hud_origins'][seq - 1]
    shadow = frame.get('terminal_shadow')
    return (origin['sequence'] == seq and origin['phase'] == 'final'
            and origin['board'] == frame['board'] and origin['facts'] == frame['facts']
            and frame['hud'].get('source') == 'hud' and bool(shadow)
            and origin['hud']['prediction'] == frame['hud']['prediction'] == shadow['hud_base'])


def metrics(rows):
    result = {'n': len(rows)}
    if not rows:
        return result
    for key in ('hud', 'aa49', 'aa50', 'rolling'):
        errors = [abs(r[key] - r['actual']) for r in rows]
        result[key] = dict(mape=round(mean(100 * e / r['actual'] for e, r in zip(errors, rows)), 2),
                           within10=sum(e * 10 <= r['actual'] for e, r in zip(errors, rows)),
                           over20=sum(e * 5 > r['actual'] for e, r in zip(errors, rows)),
                           mae=round(mean(errors)))
    return result


def evaluate(directory, before_click):
    rows, skipped, ratios = [], [], []
    for path in sorted(directory.glob('*.json')):
        if path.stem < '20261212':
            continue
        match = json.loads(path.read_bytes())
        settlement = match.get('settlement') or {}
        frames = [f for f in match.get('final_snapshots', []) if not before_click or
                  (f.get('own_clicks_before') == 0 and (f.get('seconds') or 0) > 0)]
        if not (settlement.get('reconciled') and settlement.get('blind_box_value')
                and frames and paired(match, frames[-1])):
            skipped.append(path.stem)
            continue
        frame = frames[-1]
        shadow = frame['terminal_shadow']
        base = shadow['hud_base']
        ratio = min(1.1, max(.9, median(ratios))) if len(ratios) >= 5 else 1
        prediction = calibrated_shadow(frame)
        if 'aa50' in shadow and shadow['aa50'] != prediction:
            raise ValueError('Recorded AA50 mismatch ' + path.stem)
        rolling = calibrated_shadow(frame, ratio)
        actual = settlement['blind_box_value']
        rows.append(dict(match=path.stem, sequence=frame['sequence'], hud=base, aa49=shadow['prediction'],
                         aa50=prediction, rolling=rolling, actual=actual, recorded='aa50' in shadow))
        if base >= 4_000_000:
            ratios.append(actual / base)
    dev = [r for r in rows if r['match'] <= AA50_CUTOFF]
    future = [r for r in rows if r['match'] > AA50_CUTOFF]
    return dict(development=metrics(dev), future=metrics(future),
                recorded_future=metrics([r for r in future if r['recorded']]),
                skipped=skipped, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = {key: evaluate(args.data_dir / 'matches', pre) for key, pre in
              [('terminal', False), ('before_first_click_or_timeout', True)]}
    for key, group in result.items():
        print(key, group['development'], group['future'], group['skipped'])
    args.report.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
