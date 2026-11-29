"""Second-stage localization of the Nex 2.6 zero-content stall.

Arms (all on the 721209 LaMP prompt unless noted):
  ctrl_raw        exact raw prompt (control)
  history_only    only the retrieved history + a trivial instruction
  neutral_history same malformed structure, neutral titles
  raw_no_quotes   raw prompt with all double quotes removed
  raw_first2      raw prompt with only the first two history titles
  raw_qwen        exact raw prompt on Qwen3.8-27B
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from timed_nex import phase  # noqa: E402

NEX = 'Nex-N2.6-W8A8'
QWEN = 'Qwen3.8-27B'


def latest_prompt(arm, tid):
    path = ROOT / f'results/lamp-baselines-nex26-none-20261127/{arm}/predictions.jsonl'
    rows = [json.loads(l) for l in path.read_text(encoding='utf8').splitlines() if l.strip()]
    hits = [r for r in rows if str(r['id']) == tid and r.get('prompt')]
    return max(hits, key=lambda r: r.get('attempt') or 0)['prompt']


def split_insert(raw, empty):
    i = 0
    while i < min(len(raw), len(empty)) and raw[i] == empty[i]:
        i += 1
    j = 0
    while j < min(len(raw) - i, len(empty) - i) and raw[-1 - j] == empty[-1 - j]:
        j += 1
    return i, raw[i:len(raw) - j if j else len(raw)]


def build():
    raw = latest_prompt('raw', '721209')
    empty = latest_prompt('empty', '721209')
    i, inserted = split_insert(raw, empty)
    titles = re.findall(r'"([^"]*)"', inserted)
    n_neutral = 4
    seg = max(20, (len(inserted) - 2 - 8 * n_neutral) // n_neutral)
    neutral_titles = [('A neutral sentence about unrelated topics and ordinary events. ' * 12)[:seg]
                      for _ in range(n_neutral)]
    neutral = ''.join(f', and "{t}"' for t in neutral_titles) + '.'
    first2 = ''
    if titles:
        first2 = ', and "' + titles[0] + '"'
        if len(titles) > 1:
            first2 += ', and "' + titles[1] + '"'
        if not first2.endswith('.'):
            first2 += '.'
    return {
        'ctrl_raw': raw,
        'history_only': inserted.strip(' ,') + '\n\nReply with exactly OK.',
        'neutral_history': empty[:i] + neutral + empty[i:],
        'raw_no_quotes': raw.replace('"', ''),
        'raw_first2': empty[:i] + first2 + empty[i:],
        'raw_qwen': raw,
    }


def one(group, prompt, deadline, rep, model, out):
    os.environ['PA_BENCH_ALT_MODEL'] = model
    start = time.time()
    row = {'group': group, 'repeat': rep, 'model': model,
           'prompt_chars': len(prompt), 'deadline': deadline}
    try:
        result = phase(prompt, 'none', deadline, temperature=0)
        row.update({k: result.get(k) for k in (
            'status', 'http_status', 'first_event_seconds', 'first_answer_seconds',
            'answer_chars', 'reasoning_chars', 'done_received', 'seconds',
            'finish_reason', 'request_stage', 'error')})
        row['usage'] = result.get('usage')
        row['answer_preview'] = (result.get('answer') or '')[:60]
    except Exception as exc:
        row.update(status='exception', error=f'{type(exc).__name__}: {exc}')
    row['wall_seconds'] = time.time() - start
    out.write(json.dumps(row, ensure_ascii=False) + '\n')
    out.flush()
    print('CALL', group, rep, model, row.get('status'), row.get('answer_chars'),
          row.get('seconds'), flush=True)
    return row


def summarize(rows):
    result = {}
    for group in dict.fromkeys(r['group'] for r in rows):
        rs = [r for r in rows if r['group'] == group]
        answered = [r for r in rs if (r.get('answer_chars') or 0) > 0]
        result[group] = {
            'n': len(rs), 'answered': len(answered),
            'zero_content': sum(1 for r in rs if (r.get('answer_chars') or 0) == 0
                                and (r.get('reasoning_chars') or 0) == 0),
            'http_200': sum(1 for r in rs if r.get('http_status') == 200),
            'median_seconds': statistics.median([r.get('seconds') or r['wall_seconds'] for r in rs]),
            'max_seconds': max([r.get('seconds') or r['wall_seconds'] for r in rs]),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reps', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = build()
    for key, value in prompts.items():
        print('PROMPT', key, len(value), flush=True)

    rows = []
    calls = (args.out / 'calls.jsonl').open('a', encoding='utf8')
    try:
        for group in ('ctrl_raw', 'history_only', 'neutral_history', 'raw_no_quotes', 'raw_first2'):
            for rep in range(args.reps):
                rows.append(one(group, prompts[group], 120, rep, NEX, calls))
        for rep in range(args.reps):
            rows.append(one('raw_qwen', prompts['raw_qwen'], 120, rep, QWEN, calls))
    finally:
        calls.close()
        summary = summarize(rows)
        (args.out / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
        print('SUMMARY_WRITTEN', args.out / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
