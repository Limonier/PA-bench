"""Bounded, no-retry live diagnostics; never edits experiment predictions."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from sii import load_key
from timed_nex import _phase

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/nex26-fingertip-health-20261130'
POLICY = dict(connect_seconds=10, first_content_seconds=30, idle_content_seconds=30, total_seconds=90)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'calls.jsonl').exists(), 'Preserve earlier diagnostics; do not append another run'
    os.environ.update(PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8', PA_BENCH_ALT_KEY=load_key(), PA_BENCH_REUSE_HTTPS='1')
    prompts = []
    synthetic = '--synthetic' in sys.argv
    for method in (() if synthetic else ('omem', 'mem0')):
        source = ROOT / f'results/fingertip-memory-profile100-nex26-20261128/{method}/predictions.jsonl'
        latest = {}
        for line in source.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            if row.get('status') == 'complete' and row.get('prompt'):
                latest[row['id']] = row
        assert len(latest) >= 10
        prompts.extend((method, r['id'], r['prompt']) for r in sorted(latest.values(), key=lambda r:r['id'])[:10])
    if synthetic:
        for i in range(20):
            context = '\n'.join(f'Fictional event {j}: Alex checks a calendar and then reads a book.' for j in range(20))
            prompts.append(('synthetic', str(i), context + f'\nThis is synthetic test {i}. In one sentence, describe the fictional routine.'))
    long_prompt = 'Write 600 English words explaining how to keep a simple daily work journal. Use numbered paragraphs. Begin directly with the journal advice.'
    rows = []
    def one(task):
        group, tid, prompt = task
        r = _phase(prompt, 'none', 90, temperature=0, network_policy=POLICY)
        usage = r.get('usage') or {}
        first = r.get('first_answer_seconds')
        span = (r.get('last_output_seconds', 0) - first) if first is not None else 0
        tokens = usage.get('completion_tokens')
        return dict(group=group, id=tid, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            status=r['status'], http_status=r.get('http_status'), seconds=r['seconds'],
            first_answer_seconds=first, last_output_seconds=r.get('last_output_seconds'),
            done_received=r.get('done_received'), finish_reason=r.get('finish_reason'),
            answer_chars=r.get('answer_chars'), reasoning_chars=r.get('reasoning_chars'),
            usage=usage, completion_tokens_per_generation_second=tokens/span if tokens and span>0 else None,
            completion_tokens_per_total_second=tokens/r['seconds'] if tokens else None,
            timeout_kind=r.get('timeout_kind'), error=r.get('error'))
    waves = [(1, [('health', 'OK', 'Reply with exactly OK.')]),
             (2, prompts[:2] + [('long', 'long-1', long_prompt)]),
             (5, prompts[2:10] + [('long', 'long-2', long_prompt)]),
             (10, prompts[10:20])]
    summaries = []
    for concurrency, tasks in waves:
        start = time.monotonic()
        with ThreadPoolExecutor(concurrency) as pool:
            wave = list(pool.map(one, tasks))
        elapsed = time.monotonic()-start
        with (OUT / 'calls.jsonl').open('a', encoding='utf8') as f:
            for r in wave:
                r['concurrency'] = concurrency
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
        good = [r for r in wave if r['status']=='complete']
        summary = dict(concurrency=concurrency, n=len(wave), complete=len(good), wall_seconds=elapsed,
            median_ttft=statistics.median(r['first_answer_seconds'] for r in good) if good else None,
            aggregate_completion_tokens_per_second=sum((r['usage'].get('completion_tokens') or 0) for r in wave)/elapsed,
            median_generation_tokens_per_second=statistics.median(r['completion_tokens_per_generation_second'] for r in good if r['completion_tokens_per_generation_second'] is not None) if any(r['completion_tokens_per_generation_second'] is not None for r in good) else None)
        summaries.append(summary)
        (OUT / 'summary.json').write_text(json.dumps(dict(model='Nex-N2.6-W8A8', effort='none', temperature=0, max_tokens=None, policy=POLICY, retries=0, waves=summaries),ensure_ascii=False,indent=2),encoding='utf8')
        print(json.dumps(summary), flush=True)
        if not good:
            print('Stopped after a wave with no complete response.', flush=True)
            break

if __name__ == '__main__':
    main()
