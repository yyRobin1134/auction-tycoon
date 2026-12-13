"""Refit the archived model for verification, replay the frozen live cohort without refitting."""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_tycoon.candidate_shadow import COEFFICIENTS, INTERCEPT, risk_adjusted_price, risk_features
from auction_tycoon.simulator import _parse_board, _parse_facts
from auction_tycoon.valuation import load_catalog, simulate_board_scenarios
from tools.data_paths import default_data_dir


def replay(frame, catalog, baseline):
    board = _parse_board(frame['board'])
    dist = simulate_board_scenarios(board, _parse_facts(frame['facts']), catalog)
    result = risk_adjusted_price(dist, catalog, baseline, board)
    return (result or {}).get('prediction', baseline), risk_features(dist, board, baseline)


def refit(samples):
    x = np.array([row[0] for row in samples])
    y = np.log([row[1] for row in samples])
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .01)
    z = (x - mean) / scale
    weights = np.linalg.solve(z.T @ z + 100 * np.eye(z.shape[1]), z.T @ (y - y.mean())) / scale
    return y.mean() - mean @ weights, weights


def metrics(rows):
    out = {'n': len(rows)}
    for key in ('hud', 'previous', 'current'):
        err = np.array([r[key]/r['actual'] - 1 for r in rows])
        out[key] = dict(mape=round(float(np.abs(err).mean()) * 100, 3),
                        within10=int(sum(abs(err) <= .1)), high=int(sum(err > .2)), low=int(sum(err < -.2)))
    return out


def main():
    root = default_data_dir()
    archive = json.loads((root/'review/aa54.json').read_bytes())
    catalog = load_catalog()
    train = []
    for r in archive['local_cases']:
        if not r or not r.get('prediction') or (r['actual'] or 0) < 1_000_000:
            continue
        match = json.loads((root/'matches'/(r['match'] + '.json')).read_bytes())
        _, vector = replay(match['final_snapshots'][-1], catalog, r['prediction'])
        train.append((vector, r['actual']/r['prediction']))
    intercept, weights = refit(train)
    np.testing.assert_allclose([intercept, *weights], [INTERCEPT, *COEFFICIENTS], atol=1e-8)
    rows, excluded = [], []
    for path in sorted((root/'matches').glob('20261214_*.json')):
        t = json.loads(path.read_bytes())
        if t.get('plugin_version') != '1.2.39':
            continue
        result = t['settlement']
        if not (t['final_snapshots'] and result.get('ready') and result.get('reconciled')):
            excluded.append(path.stem)
            continue
        frame = t['final_snapshots'][-1]
        origin = t['hud_origins'][frame['hud_origin_sequence'] - 1]
        assert origin['board'] == frame['board'] and origin['facts'] == frame['facts']
        hud = frame['hud']['prediction']
        prior = (frame.get('terminal_shadow') or {}).get('aa54') or hud
        current, _ = replay(frame, catalog, hud)
        actual = result['blind_box_value']
        observed = Counter(j['grade'] for j in frame['board'])
        rows.append(dict(match=path.stem, number=len(rows)+1, hud=hud, previous=prior, current=current,
                         actual=actual, error=round((current/actual-1)*100, 2), round=frame['round_no'],
                         cells=frame['valuation']['cells'], exact=frame['valuation']['exact_priced'],
                         unseen_z_estimate=frame['scenario_summary']['unseen_z_mean'],
                         observed_z=observed['Z'], actual_z=result['grade_counts'].get('Z', 0),
                         observed_s=observed['S'], actual_s=result['grade_counts'].get('S', 0)))
    external = []
    with ZipFile('dist/issue2-36275752.zip') as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.json'):
                continue
            r = next(i for i in archive['external_cases'] if i['match'] == Path(name).stem)
            f = json.loads(z.read(name))['final_snapshots'][-1]
            current, _ = replay(f, catalog, r['baseline'])
            external.append(dict(hud=r['hud'], previous=r['prediction'], current=current, actual=r['actual']))
    report = dict(train=len(train), excluded=excluded, live=metrics(rows), development=metrics(rows[:22]),
                  holdout=metrics(rows[22:34]), external=metrics(external))
    report['by_round'] = {n: metrics([r for r in rows if r['round'] == n])
                          for n in sorted({r['round'] for r in rows})}
    print(report)
    (root/'review/aa55.json').write_text(json.dumps(dict(report, rows=rows, external_cases=external),
                                                   indent=2), encoding='utf8')
    lines = ['# 1.2.39 实战终拍回放', '',
             '按有效终拍时间排序。前 22 局选择规则，后 12 局验证。正误差表示高估，负误差表示低估。金额单位为万。Z 级和 S 级的实际件数只用于复盘。', '',
             '## 验证结果', '',
             '使用 122 局历史记录拟合。在终拍最后一帧核对浮窗来源、盘面与线索。35 局结算中有 1 局没有终拍快照，未计入误差。', '',
             '|样本|局数|主预测误差|旧试算误差|新试算误差|新试算误差不超过 10%|',
             '|---|---:|---:|---:|---:|---:|',
             *[f"|{name}|{m['n']}|{m['hud']['mape']:.2f}%|{m['previous']['mape']:.2f}%|{m['current']['mape']:.2f}%|{m['current']['within10']}|"
               for name, m in [('全部实战', report['live']), ('规则选择', report['development']),
                               ('留出验证', report['holdout']), ('Issue 原样本', report['external']),
                               *[(f'第{n}回合终拍', m) for n, m in report['by_round'].items()]]], '',
             '## 偏差较大的对局', '',
             '- 第 18 局只看到 40 格。终拍记录对未见 Z 级物品的平均估值为 173.56 万，结算没有 Z 级。第 6 局也有同类偏差，未见 Z 级估值为 101.62 万。',
             '- 第 11 局未识别到 Z 级，结算有 4 件。旧试算从 603.43 万下调到 487.19 万，加重了低估。新模型保留旧试算，这局仍有偏差。',
             '- 第 7 局看到了 103 格，但没有锁定价格的图案。回放中已见物品的情景均值约 757 万，已超过实际整盒的 499 万。只调整未见区域无法修正这局。',
             '- 第 34 局已知 S 级 11 件、Z 级 1 件，但仅看到 39 格。模型已将该 Z 级计入候选，未见 Z 级估值为零不代表遗漏该物品。', '',
             '## 逐局明细', '',
             '|局|时间|回合|格数|主预测|旧试算含回退|新试算含回退|实值|新误差|Z 已见/实际|S 已见/实际|',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        prices = '|'.join(f'{r[k]/10000:.2f}' for k in ('hud','previous','current','actual'))
        lines.append(f"|{r['number']}|{r['match']}|{r['round']}|{r['cells']}|{prices}|{r['error']:+.2f}%|"
                     f"{r['observed_z']}/{r['actual_z']}|{r['observed_s']}/{r['actual_s']}|")
    (root/'review/aa55.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
