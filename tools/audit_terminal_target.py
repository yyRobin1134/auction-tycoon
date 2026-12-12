"""AA48 offline terminal estimates. Thresholds explored through 20261211_225131."""
import argparse
import json
from pathlib import Path
from statistics import mean

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.terminal_shadow import estimate

CUTOFF = '20261211_225131'


def metrics(rows, baseline='aa43', candidate='aa48'):
    if not rows:
        return {'n': 0}
    result = {'n': len(rows)}
    for key in (baseline, candidate):
        errors = [abs(r[key] - r['actual']) for r in rows]
        result[key] = {
            'mape_pct': round(mean(100 * e / r['actual'] for e, r in zip(errors, rows)), 2),
            'within_10': sum(10 * e <= r['actual'] for e, r in zip(errors, rows)),
            'mae': round(mean(errors)),
        }
    for name, sign in [('better', 1), ('worse', -1)]:
        result[name] = sum(sign * (abs(r[baseline] - r['actual']) - abs(r[candidate] - r['actual'])) > 0
                           for r in rows)
    return result


def evaluate(data):
    rows = []
    for split in ('history', 'forward'):
        for case in data[split]['cases']:
            inputs = case['input']
            base = case['predictions']['aa43']
            prediction = estimate(base, inputs)
            actual = case['actual'] or case.get('local_low_value_actual')
            rows.append(dict(match=case['match'], split=split, aa43=base, aa48=prediction,
                             cells=inputs['visible_cells'], actual=actual,
                             cohort='standard' if case['actual'] else 'other',
                             error_pct=round(100 * abs(prediction - actual) / actual, 2) if actual else None))
    scored = [r for r in rows if r['actual']]
    standard = [r for r in scored if r['cohort'] == 'standard']
    groups = {'all_scored': scored, 'standard': standard,
              'other': [r for r in scored if r['cohort'] == 'other'],
              'post_selection': [r for r in standard if r['match'] > CUTOFF]}
    for split in ('combined', 'history', 'forward'):
        subset = [r for r in standard if split == 'combined' or r['split'] == split]
        groups[split + '_dense'] = [r for r in subset if r['cells'] >= 90]
        groups[split + '_limited'] = [r for r in subset if r['cells'] < 90]
    return {'selection_cutoff': CUTOFF, 'summary': {k: metrics(v) for k, v in groups.items()}, 'cases': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    report = evaluate(json.loads(args.source.read_bytes()))
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(report['summary'])
