"""Controlled probe for Nex 2.6 zero-content stream stalls.

Groups:
  short            baseline latency
  len_2k/8k/32k/64k synthetic context length sweep
  replay_*         exact LaMP prompts that stalled
  empty_*          same LaMP questions without retrieved history
  concurrent_82341 four concurrent replays of the stubborn prompt

Writes calls.jsonl and summary.json under --out.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from timed_nex import phase  # noqa: E402

WRITE_LOCK = threading.Lock()


def latest_prompt(path, track_id):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]
    hits = [r for r in rows if str(r.get('id')) == track_id and r.get('prompt')]
    if not hits:
        raise SystemExit(f'no prompt for {track_id} in {path}')
    return max(hits, key=lambda r: r.get('attempt') or 0)['prompt']


def filler(chars):
    unit = 'The quick brown fox jumps over the lazy dog. '
    return (unit * (chars // len(unit) + 1))[:chars]


def synthetic(chars):
    return filler(chars) + '\n\nIgnore the filler above. Reply with exactly OK.'


def one(group, prompt, deadline, rep, out):
    start = time.time()
    row = {'group': group, 'repeat': rep, 'prompt_chars': len(prompt), 'deadline': deadline}
    try:
        result = phase(prompt, 'none', deadline, temperature=0)
        row.update({k: result.get(k) for k in (
            'status', 'http_status', 'first_event_seconds', 'first_answer_seconds',
            'first_output_seconds', 'last_event_seconds', 'answer_chars', 'reasoning_chars',
            'done_received', 'seconds', 'finish_reason', 'request_stage', 'error')})
        row['usage'] = result.get('usage')
        row['answer_preview'] = (result.get('answer') or '')[:60]
    except Exception as exc:
        row.update(status='exception', error=f'{type(exc).__name__}: {exc}')
    row['wall_seconds'] = time.time() - start
    with WRITE_LOCK:
        out.write(json.dumps(row, ensure_ascii=False) + '\n')
        out.flush()
    print('CALL', group, rep, row.get('status'), row.get('answer_chars'), row.get('seconds'), flush=True)
    return row


def summarize(rows):
    summary = {}
    for group in dict.fromkeys(r['group'] for r in rows):
        rs = [r for r in rows if r['group'] == group]
        answered = [r for r in rs if (r.get('answer_chars') or 0) > 0]
        zero = [r for r in rs if (r.get('answer_chars') or 0) == 0 and (r.get('reasoning_chars') or 0) == 0]
        firsts = [r['first_output_seconds'] for r in answered if r.get('first_output_seconds') is not None]
        summary[group] = {
            'n': len(rs),
            'answered': len(answered),
            'zero_content': len(zero),
            'http_200': sum(1 for r in rs if r.get('http_status') == 200),
            'median_seconds': statistics.median([r.get('seconds') or r['wall_seconds'] for r in rs]),
            'median_first_output_seconds': statistics.median(firsts) if firsts else None,
            'max_seconds': max([r.get('seconds') or r['wall_seconds'] for r in rs]),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reps', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lamp = ROOT / 'results/lamp-baselines-nex26-none-20261127'
    prompts = {
        '721209': latest_prompt(lamp / 'raw/predictions.jsonl', '721209'),
        '82341': latest_prompt(lamp / 'raw/predictions.jsonl', '82341'),
        '721209_empty': latest_prompt(lamp / 'empty/predictions.jsonl', '721209'),
        '82341_empty': latest_prompt(lamp / 'empty/predictions.jsonl', '82341'),
    }
    for key, value in prompts.items():
        print('PROMPT', key, len(value), flush=True)

    rows = []
    calls = (args.out / 'calls.jsonl').open('a', encoding='utf8')
    try:
        for rep in range(args.reps):
            rows.append(one('short', 'Reply with exactly OK.', 90, rep, calls))
        for chars, deadline in ((2000, 90), (8000, 90), (32000, 180), (64000, 180)):
            for rep in range(args.reps):
                rows.append(one(f'len_{chars}', synthetic(chars), deadline, rep, calls))
        for tid in ('721209', '82341'):
            for rep in range(args.reps):
                rows.append(one(f'replay_{tid}', prompts[tid], 120, rep, calls))
        for tid in ('721209', '82341'):
            for rep in range(args.reps):
                rows.append(one(f'empty_{tid}', prompts[f'{tid}_empty'], 120, rep, calls))
        for batch in range(2):
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(one, 'concurrent_82341', prompts['82341'], 120,
                                       batch * 4 + i, calls) for i in range(4)]
                rows.extend(f.result() for f in futures)
    finally:
        calls.close()
        summary = summarize(rows)
        (args.out / 'summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
        print('SUMMARY_WRITTEN', args.out / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
