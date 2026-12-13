"""Compare alternative candidate probabilities against recorded terminal HUDs."""
import argparse
import base64
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from statistics import mean

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.candidate_shadow import alternative_price, calibrated_price
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios
from auction_tycoon.valuation import missing_z_display_floor, repeat_price_guard
from auction_tycoon.revealed_matcher import recognize_revealed
from tools.data_paths import default_data_dir


def frames(t):
    for row in t.get('terminal_board_images', []):
        img = np.zeros((1080, 1920, 3), np.uint8)
        data = np.frombuffer(base64.b64decode(row['png']), np.uint8)
        crop = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if crop is None or crop.shape != (681, 813, 3):
            continue
        img[237:918, 267:1080] = crop[:, :, ::-1]
        yield img


def artwork(t):
    board = _parse_board(t['final_snapshots'][-1]['board'])
    out = []
    for img in frames(t):
        counts = dict(priced=0, native=0, combined=0, conflicts=0, negatives=0, false_hits=0)
        for j in board:
            if not j.outline_confirmed or not j.grade:
                continue
            if not j.revealed:
                counts['negatives'] += 1
                counts['false_hits'] += int(recognize_revealed(img, replace(j, revealed=True)) is not None)
            elif j.exact_price:
                counts['priced'] += 1
                for k in ('native', 'combined'):
                    m = recognize_revealed(img, j, multiscale=k == 'combined')
                    if m:
                        ok = m.price == j.exact_price and (not j.category or j.category == m.category)
                        counts[k] += int(ok)
                        counts['conflicts'] += int(not ok)
        out.append(counts)
    return out

def replay(match, name):
    frames = match.get('final_snapshots') or []
    if not frames:
        return None
    catalog = load_catalog()
    def predict(frame):
        original = (frame.get('hud') or {}).get('prediction') or (frame.get('valuation') or {}).get('display_prediction')
        dist = simulate_board_scenarios(_parse_board(frame['board']), _parse_facts(frame['facts']), catalog)
        baseline = original
        if original:
            guard = repeat_price_guard(dist)
            if guard:
                baseline = min(original, max((frame.get('hud') or {}).get('low') or 0, guard[0]))
            else:
                baseline = max(original, missing_z_display_floor(dist, catalog) or 0)
        prior = alternative_price(dist, catalog, baseline)
        previous = prior['prediction'] if prior else baseline
        alt = calibrated_price(dist, catalog, baseline, _parse_board(frame['board']))
        if original and not alt:
            alt = dict(prediction=baseline, mode='unchanged')
        return dict(sequence=frame.get('sequence'), hud=original, baseline=baseline, previous=previous, **(alt or {}))
    last = predict(frames[-1])
    before = None
    for f in frames:
        if f.get('own_clicks_before') or f.get('own_offer') or f.get('remaining') == 0 or (f.get('remaining') or 5) < 5:
            break
        if (f.get('seconds') or 0) > 0:
            before = f
    if before:
        last['before'] = predict(before)
    result = match.get('settlement') or {}
    return dict(match=name, actual=result.get('blind_box_value'), ready=result.get('ready'), **last)


def summarize(rows, before=False):
    pairs = [(r.get('before', {}) if before else r, r['actual']) for r in rows if r and r['actual']]
    pairs = [(r, y) for r, y in pairs if r.get('prediction') and r.get('hud')]
    out = {'pairs': len(pairs), 'changed': sum(r['prediction'] != r['baseline'] for r, _ in pairs)}
    for key in ('hud', 'baseline', 'previous', 'prediction'):
        errors = [abs(r[key]-y)/y for r, y in pairs]
        if errors:
            out[key] = dict(mape=round(mean(errors)*100, 3), within10=sum(v <= .1 for v in errors),
                            high_error=sum(v > .2 for v in errors))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        if sum(i.file_size for i in z.infolist()) > 400_000_000:
            raise ValueError('Archive too large')
        external = []
        for n in sorted(z.namelist()):
            if n.endswith('.json'):
                match = json.loads(z.read(n))
                row = replay(match, Path(n).stem)
                if row:
                    row['artwork'] = artwork(match)
                external.append(row)
    local, live = [], []
    art = Counter()
    for path in sorted((args.data_dir/'matches').glob('*.json')):
        match = json.loads(path.read_bytes())
        local.append(replay(match, path.stem))
        if match.get('terminal_board_images') and match.get('final_snapshots'):
            for counts in artwork(match):
                art.update(counts)
        if match.get('plugin_version_code') == 49 and match.get('final_snapshots'):
            frame = match['final_snapshots'][-1]
            hud = (frame.get('hud') or {}).get('prediction')
            shadow = frame.get('terminal_shadow') or {}
            result = match.get('settlement') or {}
            if hud and result.get('ready') and result.get('blind_box_value'):
                live.append(dict(match=path.stem, actual=result['blind_box_value'], hud=hud,
                                 baseline=hud, previous=hud, prediction=shadow.get('aa54') or hud))
    usable = [r for r in local if r and r['actual'] and r.get('hud') and r.get('prediction')]
    early = [r for r in usable if r['match'] <= '20261210_034345']
    late = [r for r in usable if r['match'] > '20261210_034345']
    report = {'local_artwork': dict(art), 'live_1_2_39': summarize(live), 'live_cases': live}
    print(art)
    for key, batch in [('external', external), ('local', local), ('early', early), ('late', late),
                       ('late_ready', [r for r in late if r['ready']]),
                       ('late_above_million', [r for r in late if r['actual'] >= 1_000_000]),
                       ('local_ready', [r for r in usable if r['ready']]),
                       ('local_above_million', [r for r in local if r and (r['actual'] or 0) >= 1_000_000]),
                       ('external_ready', [r for r in external if r and r['ready']])]:
        report[key] = dict(terminal=summarize(batch), before=summarize(batch, True))
        print(key,report[key])
    report.update(external_cases=external, local_cases=local)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf8')
