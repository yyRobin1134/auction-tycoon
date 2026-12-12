"""Offline AA49. All thresholds explored on records through 20261211_225131."""
import argparse
import json
from pathlib import Path

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.terminal_shadow import forecast

if __package__:
    from .audit_terminal_target import CUTOFF, metrics
else:
    from audit_terminal_target import CUTOFF, metrics


def summarize(rows):
    result = metrics(rows, 'aa43', 'aa49')
    if rows:
        comparison = metrics(rows, 'aa48', 'aa49')
        result['aa48'] = comparison['aa48']
        result['vs48'] = {k: comparison[k] for k in ('better', 'worse')}
    return result


def evaluate(data, matches):
    rows = []
    for split in ('history', 'forward'):
        for case in data[split]['cases']:
            stamp = case['match']
            frame = json.loads((matches / (stamp + '.json')).read_bytes())['final_snapshots'][-1]
            if frame['at'] != case['frame']['at'] or frame.get('sequence') != case['frame']['sequence']:
                raise ValueError('Terminal frame mismatch ' + stamp)
            base = case['predictions']['aa43']
            prior, value, level = forecast(base, case['input'], frame)
            actual = case['actual'] or case.get('local_low_value_actual')
            rows.append(dict(match=stamp, split=split, aa43=base, aa48=prior, aa49=value,
                             level=level, actual=actual, standard=bool(case['actual']),
                             error_pct=round(100 * abs(value - actual) / actual, 2) if actual else None))
    scored = [r for r in rows if r['actual']]
    normal = [r for r in scored if r['standard']]
    groups = dict(all_scored=scored, standard=normal,
                  future=[r for r in scored if r['match'] > CUTOFF],
                  changed=[r for r in scored if r['aa49'] != r['aa48']])
    for split in ('combined', 'history', 'forward'):
        subset = [r for r in normal if split == 'combined' or r['split'] == split]
        for level in ('narrow', 'moderate', 'limited'):
            groups[split + '_' + level] = [r for r in subset if r['level'] == level]
        groups[split + '_within_30_span'] = [r for r in subset if r['level'] != 'limited']
    return dict(selection_cutoff=CUTOFF, summary={k: summarize(v) for k, v in groups.items()}, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--matches', type=Path)
    args = parser.parse_args()
    report = evaluate(json.loads(args.source.read_bytes()), args.matches or args.source.parents[1] / 'matches')
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
