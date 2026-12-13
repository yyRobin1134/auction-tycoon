"""Fit only on pre-beta records. Evaluate with nested folds, then replay later matches."""
from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.band_price import band_features, band_price, evidence_level, unpack
from auction_tycoon.candidate_shadow import calibrated_price, risk_adjusted_price
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios, repeat_price_guard, missing_z_display_floor
from tools.data_paths import default_data_dir

CATALOG = load_catalog()
CUTOFF = '20261214'


def aggregate(archive, allowed):
    counts = [Counter(), Counter()]
    sizes = [0, 0]
    for row in archive:
        if row['stamp'] not in allowed or not row.get('reconciled') or row.get('residual') != 0:
            continue
        price = row['blind_box_value']
        if price < 1e6 or 5e6 <= price < 8e6:
            continue
        tier = int(price >= 8e6)
        sizes[tier] += 1
        for item in row['items']:
            if item.get('ambiguous') or not item.get('category') or not item.get('price'):
                continue
            key = (item['grade'], item['category'], item['width'] * item['height'], item['price'])
            counts[tier][key] += 1
    if not min(sizes):
        raise ValueError('Both price bands need settlement examples')
    return dict(sizes=sizes, counts=[[*k, counts[0][k], counts[1][k]]
                                     for k in sorted(counts[0].keys() | counts[1].keys())])


def parse(t, stamp, before=False):
    settlement = t.get('settlement') or {}
    frames = t.get('final_snapshots')
    if not frames or not settlement.get('blind_box_value'):
        return None
    if before:
        eligible = []
        for frame in frames:
            if (frame.get('own_clicks_before') or frame.get('own_offer')
                    or (frame.get('remaining') is not None and frame['remaining'] < 5)):
                break
            if (frame.get('seconds') or 0) > 0:
                eligible.append(frame)
        if not eligible:
            return None
        frames = eligible
    f = frames[-1]
    val = f.get('valuation') or {}
    hud = (f.get('hud') or {}).get('prediction') or val.get('display_prediction') or val.get('prediction')
    if not hud:
        return None
    board = _parse_board(f['board'])
    dist = simulate_board_scenarios(board, _parse_facts(f['facts']), CATALOG)
    if (t.get('plugin_version_code') or 0) < 47:
        guard = repeat_price_guard(dist)
        if guard:
            hud = min(hud, max((f.get('hud') or {}).get('low') or 0, guard[0]))
        else:
            hud = max(hud, missing_z_display_floor(dist, CATALOG) or 0)
    return dict(stamp=stamp, actual=settlement['blind_box_value'], hud=hud, board=board, dist=dist,
                level=evidence_level(board), round=f.get('round_no'), ready=settlement.get('ready'))


def fit(rows, archive):
    train = [r for r in rows if r['actual'] >= 1e6 and r['dist'].sampled and r['dist'].whole_value is None]
    stamps = {r['stamp'] for r in train}
    assert all(s < CUTOFF for s in stamps)
    # Every training row uses rates calculated without its own settlement.
    xx, yy = [], []
    for group in range(5):
        block = train[group::5]
        rates = unpack(aggregate(archive, stamps - {r['stamp'] for r in block}))
        for r in block:
            board, dist = r['board'], r['dist']
            prev = calibrated_price(dist, CATALOG, r['hud'], board)
            base = prev['prediction'] if prev else r['hud']
            xx.append(band_features(board, dist, CATALOG, rates, base))
            yy.append(np.log(r['actual']/1e6) - .5 * np.log(base/1e6))
    x, y = np.array(xx), np.array(yy)
    scale = np.maximum(.01, x.std(0))
    z = (x - x.mean(0)) / scale
    w = np.linalg.solve(z.T @ z + 25 * np.eye(x.shape[1]), z.T @ (y - y.mean())) / scale
    return dict(aggregate(archive, stamps), coefficients=[y.mean() - x.mean(0) @ w, *w], n=len(train))


def replay(rows, model):
    args = unpack(model), model['coefficients']
    results = []
    for r in rows:
        board, dist, hud = r['board'], r['dist'], r['hud']
        prev = risk_adjusted_price(dist, CATALOG, hud, board)
        price = band_price(dist, CATALOG, hud, board, args) or hud
        out = {k: v for k, v in r.items() if k not in ('board', 'dist')}
        out.update(previous=prev['prediction'] if prev else hud, current=price,
                   cells=sum(j.cells or 0 for j in board), grades=sum(bool(j.grade) for j in board))
        results.append(out)
    return results


def stats(rows):
    result = {'n': len(rows)}
    if not rows:
        return result
    for key in ('hud', 'previous', 'current'):
        errors = [abs(r[key]-r['actual']) / r['actual'] for r in rows]
        result[key] = [round(100*mean(errors), 3), sum(e <= .1 for e in errors), sum(e > .2 for e in errors)]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    root = default_data_dir()
    archive = [json.loads(line) for line in (root/'settlements/dataset.jsonl').read_bytes().splitlines()]
    paths = sorted((root/'matches').glob('*.json'))
    rows = [r for p in paths if (r := parse(json.loads(p.read_bytes()), p.stem))]
    old = [r for r in rows if r['stamp'] < CUTOFF]
    later = [r for r in rows if r['stamp'] >= CUTOFF]
    with ZipFile('dist/issue2-36275752.zip') as z:
        external = [parse(json.loads(z.read(n)), Path(n).stem) for n in sorted(z.namelist()) if n.endswith('.json')]
    model = fit(old, archive)
    if args.export:
        Path('auction_tycoon/band_model.json').write_text(json.dumps(model, ensure_ascii=False), encoding='utf8')
    earlier = []
    for block in np.array_split(np.arange(len(old)), 5):
        train = [r for i,r in enumerate(old) if i not in block]
        earlier.extend(replay([old[i] for i in block], fit(train, archive)))
    early_frames = [r for p in paths if p.stem >= CUTOFF
                    and (r := parse(json.loads(p.read_bytes()), p.stem, before=True))]
    before = replay(early_frames, model)
    new = replay(later, model)
    issue = replay(external, model)
    local = earlier + new
    batches = {'all': local+issue, 'local': local, 'earlier': earlier, 'live': new, 'issue': issue, 'before': before}
    for level in ('充分', '一般', '有限'):
        batches[level] = [r for r in local+issue if r['level'] == level]
    metrics = {k: stats(batch) for k,batch in batches.items()}
    for key, v in metrics.items():
        print(key,v)
    report = dict(metrics=metrics, before=before, skipped=len(paths)-len(rows), local=local, issue=issue)
    names = {'all':'全部', 'local':'本地', 'earlier':'较早历史局', 'live':'本次实战',
             'issue':'Issue 样本', 'before':'本次实战首次出价前'}
    lines = ['# 终拍估价对照报告 · 1.2.43', '',
             '每局取最后一个终拍快照，按结算价值计算绝对百分比误差，再逐局取平均。'
             f'本地缺少终拍快照或结算价值的 {len(paths)-len(rows)} 局未参与。另列首次出价前的回放，不重复计入总体。', '',
             '|范围|局数|旧试算平均误差|新试算平均误差|误差不超过 10%|误差超过 20%|',
             '|---|---:|---:|---:|---:|---:|']
    for key, v in metrics.items():
        if v['n']:
            lines.append(f"|{names.get(key,key)}|{v['n']}|{v['previous'][0]:.2f}%|{v['current'][0]:.2f}%|"
                         f"{v['current'][1]}|{v['current'][2]}|")
    lines += ['', '## 分组与验证方法', '',
              '信息充分要求至少 25 件品质已知且完整轮廓覆盖至少 80 格。少于 15 件或不足 50 格为有限，其余为一般。只使用终拍可见信息分组。',
              '较早历史局分五组轮流回放，每次只用其他组拟合物品频率与回归系数。训练行的物品频率再按五组交叉计算，排除自身结算。'
              '12 月 14 日实战与 Issue 对局不参与系数拟合，但参考了回放结果选择规则和校正幅度，仍需新局验证。'
              '旧试算按 1.2.42 逻辑重放。历史版本不同，缺少浮窗值时使用记录的估价。', '',
              '## 逐局结果', '', '价格单位为万。正误差为高估，负误差为低估。', '',
              '|对局|信息|格数|已知品质件数|旧试算|新试算|实值|新误差|', '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in local + issue:
        lines.append(f"|{row['stamp']}|{row['level']}|{row['cells']}|{row['grades']}|"
                     f"{row['previous']/1e4:.2f}|{row['current']/1e4:.2f}|{row['actual']/1e4:.2f}|"
                     f"{(row['current']/row['actual']-1)*100:+.2f}%|")
    (root/'review/aa56.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    (root/'review/aa56.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
