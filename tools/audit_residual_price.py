"""Compare against frozen out-of-fold AA56 predictions. Exploratory, not a blind test."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_band_price import CATALOG, CUTOFF, default_data_dir, parse, stats, band_price, fit as fit_band
from auction_tycoon.residual_price import features, adjust, bid_signal


def sample(t, r, before=False):
    row = parse(t, r['stamp'], before)
    assert row['level'] == r['level'] and row['actual'] == r['actual']
    frames = t['final_snapshots']
    if before:
        for i, f in enumerate(frames):
            if f.get('own_clicks_before') or f.get('own_offer') or (f.get('remaining') is not None and f['remaining'] < 5):
                frames = frames[:i]
                break
        frames = [f for f in frames if (f.get('seconds') or 0) > 0]
    f = frames[-1]
    # Use the recorded high-water mark and timestamp, never later bids.
    bids = [b for b in t.get('rival_bids', []) if b['amount'] <= (f.get('rival_highest_seen') or 0)
            and b['at'] <= f['at']]
    row.update(base=r['current'], bounds=f.get('display_range'), signal=bid_signal(bids))
    if r['stamp'] >= CUTOFF or before:
        assert (band_price(row['dist'], CATALOG, row['hud'], row['board']) or row['hud']) == row['base']
    return row


def fit(rows):
    params = {}
    for level in ('一般', '有限'):
        data = []
        for r in rows:
            if r['level'] != level or min(r['base'], r['actual']) < 1e6 or r['dist'].whole_value is not None:
                continue
            x = features(r['base'], r['board'], r['dist'], r['bounds'], r['signal'], level)
            if x:
                data.append((x, np.log(r['actual']/r['base'])))
        x, y = map(np.asarray, zip(*data))
        scale = np.maximum(x.std(0), .0001)
        z = np.clip((x-x.mean(0))/scale, -2.5, 2.5)
        w = np.ones(len(z))
        for _ in range(8):
            offset = np.average(y, weights=w)
            coef = np.linalg.solve((z.T*w)@z + np.eye(z.shape[1])*20, (z.T*w)@(y-offset))
            w = 1/np.maximum(.03, abs(y-offset-z@coef))
            w /= w.mean()
        params[level] = dict(n=len(y), mean=x.mean(0).tolist(), scale=scale.tolist(),
                             offset=float(offset), coef=coef.tolist())
    return params


def replay(rows, model):
    results = []
    for r in rows:
        value = adjust(r['base'], r['board'], r['dist'], r['bounds'], r['signal'], model)
        results.append(dict(stamp=r['stamp'], level=r['level'], actual=r['actual'], hud=r['hud'],
                            previous=r['base'], current=value))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    root = default_data_dir()
    out = root/'review'
    frozen = json.loads((out/'aa56.json').read_bytes())
    def local(r, before=False):
        return sample(json.loads((root/'matches'/(r['stamp']+'.json')).read_bytes()), r, before)
    old = [local(r) for r in frozen['local'] if r['stamp'] < CUTOFF]
    later = [local(r) for r in frozen['local'] if r['stamp'] >= CUTOFF]
    with ZipFile('dist/issue2-36275752.zip') as z:
        external = {Path(n).stem: json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
    issue = [sample(external[r['stamp']], r) for r in frozen['issue']]
    assert len({r['stamp'] for r in old+later+issue}) == len(old+later+issue)
    model = fit(old)
    earlier = []
    archive = [json.loads(line) for line in (root/'settlements/dataset.jsonl').read_bytes().splitlines()]
    def reprice(train, block):
        from auction_tycoon.band_price import unpack
        data = fit_band(train, archive)
        args = unpack(data), data['coefficients']
        return [dict(r, base=band_price(r['dist'], CATALOG, r['hud'], r['board'], args) or r['hud'])
                for r in block]
    for block in np.array_split(np.arange(len(old)), 5):
        train = [r for i,r in enumerate(old) if i not in block]
        test = reprice(train, [old[i] for i in block])
        assert [r['base'] for r in test] == [old[i]['base'] for i in block]
        inner = []
        for fold in np.array_split(np.arange(len(train)), 5):
            inner.extend(reprice([r for i,r in enumerate(train) if i not in fold], [train[i] for i in fold]))
        earlier.extend(replay(test, fit(inner)))
    live = replay(later, model)
    other = replay(issue, model)
    before = replay([local(r, True) for r in frozen['before']], model)
    rows = earlier+live+other
    batches = {'全部': rows, '历史': earlier, '近期': live, 'Issue': other, '首次出价前': before}
    for level in ('充分', '一般', '有限'):
        batches[level] = [r for r in rows if r['level'] == level]
        batches['近期'+level] = [r for r in live if r['level'] == level]
    metrics = {k: stats(v) for k,v in batches.items()}
    lines = ['# 1.2.44 终拍试算回放', '',
             '以每局最后快照的绝对百分比误差取平均。首次出价前单独统计。分组沿用 1.2.43。',
             '历史局按五折验证。每折排除测试局后，再对训练局分五折生成残差训练样本。'
             '近期和 Issue 未拟合系数，但参与方案选择。结果仅供开发对比，仍需新局盲测。', '',
             '|分组|局数|旧试算|新试算|误差 ≤10% 局数|误差 >20% 局数|','|---|---:|---:|---:|---:|---:|']
    for k,v in metrics.items():
        print(k, v)
        if v['n']:
            lines.append(f"|{k}|{v['n']}|{v['previous'][0]}%|{v['current'][0]}%|{v['current'][1]}|{v['current'][2]}|")
    (out/'aa57.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    (out/'aa57.json').write_text(json.dumps(dict(metrics=metrics,rows=rows,before=before), ensure_ascii=False, indent=2), encoding='utf8')
    if args.export:
        Path('auction_tycoon/residual_model.json').write_text(json.dumps(model, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
