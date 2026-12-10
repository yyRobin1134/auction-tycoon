"""检查拍卖大亨的本地对局、估值和模型训练状态。"""

import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.data_paths import configured_data_path, is_rich_tier_settlement, match_value_exclusions

TRAIN_REPORT = ROOT / 'auction_tycoon' / 'ml' / 'train_report.json'
LOG_ENTRY = re.compile(r'^\[([^\]]+)\]')
LOG_ERROR = re.compile(r'\b(?:Traceback|NameError|ERROR)\b', re.IGNORECASE)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('expected an object')
    return value


def summarize_accuracy(matches: list[tuple[str, dict]], field: str) -> tuple[int, float, float]:
    errors = []
    for _, match in matches:
        actual = match['settlement'].get('blind_box_value')
        if not isinstance(actual, (int, float)) or not math.isfinite(actual) or actual <= 0:
            continue
        final_frames = match.get('final_snapshots') or []
        reports = [
            row for row in (match.get('valuation_history') or [])
            if row.get('phase') == 'final'
        ]
        if not reports and final_frames:
            reports = [final_frames[-1].get('valuation') or {}]
        prediction = next((row[field] for row in reversed(reports)
                           if isinstance(row.get(field), (int, float)) and math.isfinite(row[field])
                           and row[field] > 0), None)
        if prediction is not None:
            errors.append((prediction - actual) / actual)
    if not errors:
        return 0, 0.0, 0.0
    return len(errors), sum(map(abs, errors)) / len(errors), sum(errors) / len(errors)


def format_accuracy(stats: tuple[int, float, float]) -> str:
    count, mape, bias = stats
    return f'{count} 局 MAPE {mape:.1%}，偏差 {bias:+.1%}' if count else '无可比数据'


def summarize_funds(matches: list[tuple[str, dict]]) -> tuple[int, int, list[str]]:
    won = [match['settlement'] for _, match in matches if match['settlement'].get('outcome') == 'won']
    net = sum(match['settlement'].get('own_pnl') or 0 for _, match in matches)
    losses = [stamp for stamp, match in matches
              if match['settlement'].get('outcome') == 'won' and (match['settlement'].get('own_pnl') or 0) < 0]
    return len(won), net, losses


def count_log_errors(log_file: Path) -> tuple[int, str]:
    count, last = 0, ''
    timestamp, lines = '', []
    with log_file.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if match := LOG_ENTRY.match(line):
                entry = ''.join(lines)
                if 'auction_tycoon' in entry.casefold() and LOG_ERROR.search(entry):
                    count, last = count + 1, timestamp
                timestamp, lines = match[1], []
            lines.append(line)
    entry = ''.join(lines)
    if 'auction_tycoon' in entry.casefold() and LOG_ERROR.search(entry):
        count, last = count + 1, timestamp
    return count, last or '时间未知'


def health_lines(data_dir: Path, recent: int, log_file: Path | None = None,
                 *, train_report: Path = TRAIN_REPORT) -> tuple[str, ...]:
    dataset = data_dir / 'settlements' / 'dataset.jsonl'
    rows = []
    bad_rows = 0
    if dataset.is_file():
        try:
            with dataset.open('rb') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict) or not isinstance(row.get('stamp'), str) or not row['stamp']:
                            raise ValueError('missing settlement stamp')
                        if row.get('residual') is not None and type(row['residual']) is not int:
                            raise ValueError('invalid settlement residual')
                    except ValueError:
                        bad_rows += 1
                    else:
                        rows.append(row)
        except OSError:
            bad_rows += 1
    # 同一对局的重复写入以最后一条为准。
    settlements = {row['stamp']: row for row in rows if row.get('stamp')}
    reconciled = sum(row.get('reconciled', row.get('residual') == 0) and row.get('residual') == 0
                     for row in settlements.values())
    match_count = len(settlements)
    # Old diagnostic datasets may contain no recorded values at all. Preserve their
    # historical reporting, label it, and never treat it as a rich-tier count.
    legacy_values = bool(settlements) and all('blind_box_value' not in row for row in settlements.values())
    rich = {stamp: row for stamp, row in settlements.items()
            if row.get('reconciled', row.get('residual') == 0) and row.get('residual') == 0
            and is_rich_tier_settlement(row)}
    excluded = reconciled - len(rich)
    residuals = [f'{stamp} {row["residual"]:+,}' for stamp, row in settlements.items() if row.get('residual')]
    reconciliation = f'{match_count} 局，零差额率 {reconciled / match_count:.1%}' if match_count else '无结算数据'
    if not legacy_values:
        reconciliation += f'，富豪场零差额 {len(rich)} 局，排除低值或无效价值 {excluded} 局'
    if residuals:
        reconciliation += '，差额 ' + '、'.join(residuals)
    if bad_rows:
        reconciliation += f'，跳过坏记录 {bad_rows} 条'

    matches = []
    bad_matches = 0
    for path in sorted((data_dir / 'matches').glob('*.json')):
        try:
            match = read_json(path)
            result = match.get('settlement')
            if result is not None and not isinstance(result, dict):
                raise ValueError('invalid match settlement')
        except (OSError, ValueError):
            bad_matches += 1
            continue
        if result and result.get('ready'):
            matches.append((path.stem, match))
    # Funds stay on all ready live matches; only pricing metrics use rich-tier rows.
    latest = matches[-recent:]
    pricing_matches = matches if legacy_values else [
        (stamp, match) for stamp, match in matches
        if (stamp in rich if dataset.is_file() else
            (match['settlement'].get('reconciled') and match['settlement'].get('residual') == 0
             and is_rich_tier_settlement(match['settlement'])))
    ]
    pricing_latest = pricing_matches[-recent:]
    raw_all = summarize_accuracy(pricing_matches, 'prediction')
    raw_recent = summarize_accuracy(pricing_latest, 'prediction')
    display_all = summarize_accuracy(pricing_matches, 'display_prediction')
    display_recent = summarize_accuracy(pricing_latest, 'display_prediction')
    accuracy_warn = bad_matches or not raw_recent[0] or not display_recent[0] or any(
        stats[1] > .25 or abs(stats[2]) > .08 for stats in (raw_recent, display_recent)
    )
    accuracy = (
        f'原始全量 {format_accuracy(raw_all)}，近 {recent} 局 {format_accuracy(raw_recent)}'
        f'｜展示（含启用时的 R2）全量 {format_accuracy(display_all)}，近 {recent} 局 {format_accuracy(display_recent)}'
    )
    if legacy_values:
        accuracy += '，旧数据缺少结算价值，沿用原始口径'
    else:
        match_exclusions = match_value_exclusions(data_dir)
        accuracy += (f'，富豪场口径（排除可用对局 {len(matches) - len(pricing_matches)} 局；'
                     f'原始对局低值 {match_exclusions["match_files_low_value"]} 局）')
    if bad_matches:
        accuracy += f'，跳过坏对局 {bad_matches} 个'

    won_all, net_all, losses = summarize_funds(matches)
    won_recent, net_recent, _ = summarize_funds(latest)
    funds_status = 'ALERT' if losses else 'OK' if matches else 'WARN'
    funds = f'全量获拍 {won_all} 局，净收益 {net_all:+,}｜近 {recent} 局获拍 {won_recent} 局，净收益 {net_recent:+,}'
    if losses:
        funds += '，亏损对局 ' + '、'.join(losses)

    if log_file is None or not log_file.is_file():
        log_status, log_text = 'WARN', '未提供可读日志'
    else:
        errors, last = count_log_errors(log_file)
        log_status = 'WARN' if errors else 'OK'
        log_text = f'{errors} 次' + (f'，最近 {last}' if errors else '')

    try:
        trained = read_json(train_report).get('reconciled_live_count') if train_report.is_file() else None
    except (OSError, ValueError):
        trained = None
    if type(trained) is not int or trained < 0:
        trained = None
    if trained is None or not match_count:
        training_status, training = 'WARN', '缺少训练基线或结算数据'
    else:
        current = reconciled if legacy_values else len(rich)
        added = current - trained
        training_status = 'WARN' if added >= 20 or added < 0 else 'OK'
        training = f'训练时已对账 {trained} 局，当前 {current} 局'
        training += '（旧数据口径）' if legacy_values else f'（富豪场，排除 {excluded} 局）'
        if added < 0:
            training += '，当前记录少于训练基线'
        else:
            training += f'，新增 {added} 局'
        if added >= 20:
            training += '，可运行 tools/train_local_ai.py --auto-gate'

    reconciliation_status = 'OK' if match_count and reconciled == match_count and not bad_rows else 'WARN'
    return (
        f'[{reconciliation_status}] 对账健康 {reconciliation}',
        f'[{"WARN" if accuracy_warn else "OK"}] 估值准度 {accuracy}',
        f'[{funds_status}] 资金安全 {funds}',
        f'[{log_status}] 运行异常 {log_text}',
        f'[{training_status}] 重训节奏 {training}',
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=configured_data_path())
    parser.add_argument('--log-file', type=Path)
    parser.add_argument('--recent', type=int, default=20)
    args = parser.parse_args()
    if args.data_dir is None:
        parser.error('请传入 --data-dir 或设置 AUCTION_TYCOON_DATA_DIR')
    if args.recent < 1:
        parser.error('--recent 必须大于零')
    for line in health_lines(args.data_dir, args.recent, args.log_file):
        print(line)


if __name__ == '__main__':
    main()
