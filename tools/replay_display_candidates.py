"""Replay fixed terminal display candidates against local recordings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys
from types import MappingProxyType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auction_tycoon.item_priors import ItemPriors
from auction_tycoon.reviewed_labels import load_reviewed_crop_labels
from auction_tycoon.simulator import _parse_board, _parse_facts, load_recorded_matches
from auction_tycoon.valuation import load_catalog
from tools.data_paths import default_data_dir, is_rich_tier_settlement, reconciled_settlements
from tools.evaluate_hidden_value import MissingTerminalPrediction, _FoldR2, fit_terminal_models, terminal_variants
from tools.evaluate_item_priors import archive_settlements, count_inputs, load_settlements
from tools.evaluate_round_forecasts import _trusted_total
from tools.hidden_value_calibration import HiddenComponentModel

PRICE_GATE = 7_000_000
HIGH_ACTUAL = 10_000_000
SCREEN_P90_GATE = 10_000_000
VISIBLE_CELL_GATE = 60
FIT_VERSION = 1
AA43_SELECTION_CUTOFF = '20261211_225131'
PREDICTIONS = ('aa22_baseline', 'aa23', 'aa24', 'aa25', 'aa26', 'aa27', 'aa28', 'aa29_high', 'aa29', 'aa30',
               'aa39', 'aa43')
PAIRS = tuple((variant, PREDICTIONS[0]) for variant in PREDICTIONS[1:]) + (
    ('aa25', 'aa24'), ('aa26', 'aa25'), ('aa27', 'aa26'), ('aa28', 'aa27'),
    ('aa29_high', 'aa28'), ('aa29', 'aa28'), ('aa29', 'aa29_high'), ('aa30', 'aa29'),
    ('aa30', 'recorded_hud'), ('aa39', 'aa30'), ('aa43', 'aa39'), ('aa43', 'aa30'),
)


def _positive(value):
    return value if type(value) is int and value > 0 else None


def _half_up(numerator, divisor=2):
    return (numerator + divisor // 2) // divisor


def sparse_display_candidates(aa30, cells, base, p10, p90, dashed_z, quote):
    """Apply AA39 and AA43 once, using only finite integer values from the observed frame."""
    base, p10, p90, quote = map(_positive, (base, p10, p90, quote))
    aa39 = aa30
    if (cells < VISIBLE_CELL_GATE and base and p10 and p90 and p10 <= p90 and min(base, p90) > aa30
            and base >= PRICE_GATE and (aa30 < p10 or aa30 >= HIGH_ACTUAL)):
        aa39 = round((3 * aa30 + p90) / 4)
    aa43 = aa39
    if dashed_z and base and quote and max(base, quote) < aa39:
        aa43 = max(base, quote)
    return aa39, aa43


def display_candidates(variants, cells, quote, game_upper, snapshot_prediction, *, dashed_z=False):
    baseline = variants['baseline']
    base, r2, online = baseline['base'], baseline['r2'], baseline['rival']
    p10, p90 = baseline['scenario_p10_p90']
    non_z, components = variants['non_z']['rival'], variants['components']['rival']
    high_base = base >= PRICE_GATE
    sparse = cells < VISIBLE_CELL_GATE
    quote, game_upper, snapshot_prediction = map(_positive, (quote, game_upper, snapshot_prediction))

    aa23 = variants['half_screen_pull']['rival'] if p90 >= SCREEN_P90_GATE else _half_up(r2 + online)
    aa24 = online + _half_up(max(p90 - online, 0), 8) if high_base else r2
    if high_base:
        aa25 = online + _half_up(3 * (aa24 - online), 4) if game_upper and game_upper < online else aa24
    else:
        aa25 = _half_up(r2 + online) if sparse else min(r2, non_z)

    protected = (not high_base and not sparse and r2 == online
                 and game_upper is not None and game_upper >= online)
    aa26 = online if protected else aa25
    exception = protected and components < online and 100 * non_z <= 99 * online
    aa27 = aa25 if exception else aa26
    aa28 = aa27
    if not high_base and not protected and game_upper:
        if game_upper < online and aa27 < online:
            aa28 = online
        elif sparse and quote:
            aa28 = _half_up(aa27 + median((aa27, quote, base)))

    aa29_high = aa28
    if high_base and snapshot_prediction and game_upper and min(snapshot_prediction, game_upper) > aa28:
        aa29_high = min(snapshot_prediction, game_upper)
    aa29 = aa29_high
    if not high_base and not protected and _positive(base) and snapshot_prediction:
        lower_anchor = max(base, snapshot_prediction)
        if lower_anchor < aa28:
            aa29 = lower_anchor

    aa30 = aa29
    if not protected and quote and quote >= PRICE_GATE and game_upper and min(quote, game_upper) > aa29:
        aa30 = min(quote, game_upper)
    aa39, aa43 = sparse_display_candidates(aa30, cells, base, p10, p90, dashed_z, quote)
    return dict(zip(PREDICTIONS, (online, aa23, aa24, aa25, aa26, aa27, aa28, aa29_high, aa29, aa30, aa39, aa43))), {
        'high_base': high_base, 'sparse': sparse, 'aa26_protected': protected, 'aa27_exception': exception,
        'aa39_applied': aa39 != aa30, 'aa43_applied': aa43 != aa39,
    }


def _game_range(frame):
    interval = frame.get('display_range')
    if isinstance(interval, (tuple, list)) and len(interval) == 2:
        lower, upper = interval
        if type(lower) is int and _positive(upper) and 0 <= lower <= upper:
            return lower, upper
    return None


def _matching_hud(frame, origins):
    hud = frame.get('hud') or {}
    prediction = _positive(hud.get('prediction'))
    if hud.get('source') != 'hud' or prediction is None:
        return None, 'missing_recorded_hud'
    origin = next((r for r in origins if r['sequence'] == frame.get('hud_origin_sequence')), None)
    fields = ('round_no', 'board', 'facts', 'display_range', 'hud', 'highest',
              'leader_is_self', 'rival_highest_seen', 'own_clicks_before')
    if origin is None or origin.get('phase') != 'final' or any(origin.get(key) != frame.get(key) for key in fields):
        return None, 'missing_matching_hud_origin'
    if origin.get('own_offer') != frame.get('own_offer'):
        zero_without_clicks = (frame.get('own_clicks_before') == 0 and frame.get('leader_is_self') is False
                               and {origin.get('own_offer'), frame.get('own_offer')} == {None, 0})
        if not zero_without_clicks:
            return None, 'missing_matching_hud_origin'
    return prediction, None


def _candidate_row(stamp, archive, variants, cells, quote):
    frame = archive['final_snapshots'][-1]
    interval = _game_range(frame)
    snapshot_prediction = _positive((frame.get('valuation') or {}).get('prediction'))
    dashed_z = any(item.get('grade') == 'Z' and item.get('outline_confirmed') is False for item in frame['board'])
    predictions, conditions = display_candidates(variants, cells, quote, interval[1] if interval else None,
                                                 snapshot_prediction, dashed_z=dashed_z)
    predictions['recorded_hud'], hud_gap = _matching_hud(frame, archive.get('hud_origins') or [])
    return {
        'match': stamp, 'frame': {key: frame.get(key) for key in ('sequence', 'at', 'seconds', 'own_clicks_before',
                                                                  'hud_origin_sequence')},
        'input': {'visible_cells': cells, 'observed_quote': quote, 'game_display_range': interval, 'dashed_z': dashed_z,
                  'snapshot_valuation_prediction': snapshot_prediction,
                  'baseline': variants['baseline'], 'non_z': variants['non_z']['rival'],
                  'components': variants['components']['rival'],
                  'half_screen_pull': variants['half_screen_pull']['rival']},
        'conditions': conditions, 'predictions': predictions, 'hud_gap': hud_gap,
    }


def _metrics(rows):
    scored = [row for row in rows if row['actual'] is not None]
    groups = {'all': scored, 'under_10m': [r for r in scored if r['actual'] < HIGH_ACTUAL],
              'at_least_10m': [r for r in scored if r['actual'] >= HIGH_ACTUAL]}
    summary = {}
    for group_name, group in groups.items():
        metrics, paired = {}, {}
        for name in (*PREDICTIONS, 'recorded_hud'):
            errors = [(r['predictions'][name] - r['actual'], r['actual']) for r in group
                      if r['predictions'][name] is not None]
            metrics[name] = {'matches': len(errors), 'mae': mean(abs(e) for e, _ in errors) if errors else None,
                             'relative_bias': mean(e / a for e, a in errors) if errors else None}
        for candidate, baseline in PAIRS:
            pairs = [(r['match'], r['actual'], r['predictions'][baseline], r['predictions'][candidate])
                     for r in group if r['predictions'][baseline] is not None and r['predictions'][candidate] is not None]
            gains = [(stamp, abs(before - actual) - abs(after - actual)) for stamp, actual, before, after in pairs]
            changed = [stamp for stamp, actual, before, after in pairs if before != after]
            largest = max(gains, key=lambda pair: pair[1], default=None)
            removed_gain = largest[1] if largest and largest[1] > 0 else 0
            paired[f'{candidate}_vs_{baseline}'] = {
                'matches': len(pairs), 'better': sum(gain > 0 for _, gain in gains),
                'tied': sum(gain == 0 for _, gain in gains), 'worse': sum(gain < 0 for _, gain in gains),
                'prediction_changes': changed, 'total_absolute_error_reduction': sum(gain for _, gain in gains),
                'largest_gain_match': largest[0] if removed_gain else None,
                'total_reduction_without_largest_gain': sum(gain for _, gain in gains) - removed_gain,
            }
        summary[group_name] = {'matches': len(group), 'metrics': metrics, 'paired': paired}
    return summary


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _freeze_fit(data_dir, history, catalog):
    cutoff = history['development_cutoff']
    settlements = {stamp: row for stamp, row in load_settlements(data_dir).items() if stamp <= cutoff}
    train = tuple(case for case in load_recorded_matches(data_dir / 'matches')
                  if case.name in settlements and case.actual == settlements[case.name]['blind_box_value'])
    training_matches = sorted(case.name for case in train)
    if training_matches != sorted(row['match'] for row in history['history_cases']):
        raise ValueError('Frozen fit requires the same training matches as the AA22 history report')
    archived = {case.name: _read_json(data_dir / 'matches' / f'{case.name}.json') for case in train}
    reviews = {key: label for key, label in load_reviewed_crop_labels(data_dir).items() if key[0] <= cutoff}
    by_match = defaultdict(dict)
    for (stamp, row, col), label in reviews.items():
        by_match[stamp][row, col] = label
    count_rows, _ = count_inputs(settlements, archive_settlements(), reviews)
    priors, r2, components, metadata = fit_terminal_models(data_dir, train, settlements, archived, count_rows,
                                                            catalog, by_match)
    return {
        'fit_version': FIT_VERSION, 'development_cutoff': cutoff, 'training_matches': training_matches,
        'training': metadata, 'counts': [[*key, count] for key, count in sorted(priors.counts.items())],
        'r2': {name: getattr(r2, name).tolist() for name in ('coefficients', 'mean', 'scale')},
        'components': {name: getattr(components, name).tolist() for name in ('z_probability', 'z_value', 'non_z')},
    }


def frozen_terminal_models(fit):
    priors = ItemPriors(MappingProxyType({tuple(row[:-1]): row[-1] for row in fit['counts']}))
    r2 = _FoldR2(**{name: np.asarray(vector) for name, vector in fit['r2'].items()})
    components = HiddenComponentModel(**{name: np.asarray(vector) for name, vector in fit['components'].items()},
                                      training_counts=fit['training']['label_counts'])
    return priors, r2, components


def _forward_cases(data_dir, fit, catalog):
    priors, r2, components = frozen_terminal_models(fit)
    settlements, _ = reconciled_settlements(data_dir, include_low_value=True)
    settlements = settlements or {}
    rows, skipped = [], []
    for path in sorted((data_dir / 'matches').glob('*.json')):
        if path.stem <= fit['development_cutoff']:
            continue
        archive = _read_json(path)
        snapshots = archive.get('final_snapshots') or []
        if not snapshots or not snapshots[-1].get('board') or not isinstance(snapshots[-1].get('facts'), list):
            skipped.append({'match': path.stem, 'reason': 'missing_terminal_board_or_facts'})
            continue
        frame = snapshots[-1]
        case = SimpleNamespace(name=path.stem, board=_parse_board(frame['board']), facts=_parse_facts(frame['facts']),
                               display_range=_game_range(frame))
        try:
            dist, _, quote, variants = terminal_variants(case, snapshots, catalog, priors, r2, components)
        except MissingTerminalPrediction:
            skipped.append({'match': path.stem, 'reason': 'missing_terminal_prediction'})
            continue
        row = _candidate_row(path.stem, archive, variants, dist.cells, quote[0])
        settlement = settlements.get(path.stem) or {}
        actual = _trusted_total(archive, settlement)
        row['actual'] = actual if is_rich_tier_settlement(settlement) else None
        row['local_low_value_actual'] = actual if row['actual'] is None else None
        rows.append(row)
    return rows, skipped


def evaluate(data_dir, history, fit, catalog):
    if (fit['fit_version'] != FIT_VERSION or fit['development_cutoff'] != history['development_cutoff']
            or fit['training_matches'] != sorted(row['match'] for row in history['history_cases'])):
        raise ValueError('Frozen fit does not match the AA22 history report')
    fold_by_match = {stamp: fold['name'] for fold in history['folds'] for stamp in fold['held_out']}
    historical = []
    for source in history['history_cases']:
        stamp = source['match']
        archive = _read_json(data_dir / 'matches' / f'{stamp}.json')
        if _positive(archive['final_snapshots'][-1].get('rival_highest_seen')) != source['observed_quote']:
            raise ValueError(f'AA22 quote does not match terminal capture for {stamp}')
        row = _candidate_row(stamp, archive, source['variant'], source['visible_cells'], source['observed_quote'])
        historical.append({**row, 'actual': source['actual'], 'fold': fold_by_match[stamp]})
    forward, skipped = _forward_cases(data_dir, fit, catalog)
    post_selection = [row for row in forward if row['match'] > AA43_SELECTION_CUTOFF]
    def applications(rows):
        return {name: sum(row['conditions'][f'{name}_applied'] for row in rows) for name in ('aa39', 'aa43')}

    return {
        'development_cutoff': history['development_cutoff'], 'training': fit['training'],
        'notes': [
            'Historical baseline is the AA22 held-out reconstruction. Forward baseline uses the frozen historical fit.',
            'Recorded HUD is available only when its origin matches the terminal frame.',
            'A zero own offer and a missing own offer are equivalent for HUD pairing only when the opponent leads '
            'and no own final click was observed. This does not establish pre-bid timing.',
            'Verified local sub-million settlements are listed separately from rich-tier metrics.',
            'AA39 and AA43 were chosen after inspecting the development records through the AA43 selection cutoff.',
            'All candidates use the last recorded terminal frame and its captured quote prefix. '
            'The frame does not establish pre-bid timing.',
            'Only error summaries use settlement totals. These candidates have no effect on the plugin.',
        ],
        'history': {'cases': historical, 'summary': _metrics(historical), 'applications': applications(historical)},
        'forward': {'cases': forward, 'summary': _metrics(forward), 'skipped': skipped, 'applications': applications(forward)},
        'post_aa43_selection': {'cutoff': AA43_SELECTION_CUTOFF, 'cases': post_selection,
                                'summary': _metrics(post_selection), 'applications': applications(post_selection)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--aa22-report', type=Path, required=True)
    parser.add_argument('--frozen-fit', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--freeze-fit', action='store_true', help='Create the historical fit once before forward replay')
    args = parser.parse_args()
    history, catalog = _read_json(args.aa22_report), load_catalog()
    if args.freeze_fit:
        if args.frozen_fit.exists():
            parser.error('Frozen fit already exists. Omit --freeze-fit to replay with it.')
        fit = _freeze_fit(args.data_dir, history, catalog)
        with args.frozen_fit.open('x', encoding='utf-8') as stream:
            json.dump(fit, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    else:
        fit = _read_json(args.frozen_fit)
    report = evaluate(args.data_dir, history, fit, catalog)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for label in ('history', 'forward'):
        result = report[label]
        print(label, 'captured:', len(result['cases']), 'scored:', result['summary']['all']['matches'])


if __name__ == '__main__':
    main()
