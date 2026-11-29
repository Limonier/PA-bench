"""Frozen LaMP A cohort, GPG raw+profile, Nex2.6 none, without token caps."""
import os
os.environ['USE_TORCH'] = '0'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
import subprocess
import sys
import time

from run_lamp_gpg512 import ROOT, MANIFEST, cohort, retrieve, history_for, sha
from official_lamp_inputs import tokenizer, scope
from lamp_bm25 import template_names
from digital_twin_methods import create
from timed_nex import phase, failure_diagnostic, request_model
from track_retry import retryable

MODEL = 'Nex-N2.6-W8A8'
LOCK = Lock()

def append(path, row):
    with LOCK, path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')

class UncappedTokenizer:
    """Keep upstream templates while disabling their per-field truncation."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text, **kwargs):
        kwargs.pop('max_length', None)
        kwargs['truncation'] = False
        return self.tokenizer(text, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

def pack(task, question, selected, profile, digest):
    raw = scope[template_names[task]](question['input'], selected, 512,
                                     UncappedTokenizer(tokenizer()))
    parts = ['Personal profile: ' + profile.strip()]
    if task == 7:
        parts.insert(0, 'Guided analysis: ' + digest.strip())
    parts.append(raw)
    return '\n\n'.join(parts)

def generate(messages):
    return phase(None, 'none', None, messages=messages, temperature=0)

def predict(task, question, gold, out, attempt=1, request=generate):
    start = time.monotonic()
    row = dict(task=task, id=str(question['id']), gold=gold, attempt=attempt,
               status='running', answer='', stages=[], model=MODEL, current_stage='retrieve')
    folder = out / 'tracks' / str(task) / str(question['id'])
    folder.mkdir(parents=True, exist_ok=True)
    def call(messages, **kwargs):
        stage = ('digestion', 'profile', 'answer')[len(row['stages'])]
        row['current_stage'] = stage
        append(out / 'calls.jsonl', dict(task=task, id=row['id'], attempt=attempt,
               stage=stage, event='start', time=time.time()))
        response = request(messages)
        entry = dict(stage=stage, **response)
        row['stages'].append(entry)
        append(out / 'calls.jsonl', dict(task=task, id=row['id'], attempt=attempt,
               stage=stage, event='end', status=response['status'],
               usage=response.get('usage'), seconds=response['seconds'], time=time.time()))
        if response['status'] != 'complete' or not response.get('answer', '').strip():
            raise RuntimeError('Model stage did not complete')
        return response['answer']
    try:
        selected = retrieve(task, question)
        if not selected:
            raise ValueError('No historical records')
        row['history_ids'] = [str(item.get('id', '')) for item in selected]
        row['history_count'] = len(selected)
        memory = create('gpg', task=f'lamp{task}', chat=call)
        memory.update(history_for(task, selected))
        row.update(digest=memory.digest, generated_profile=memory.profile)
        row['current_stage'] = 'pack'
        prompt = pack(task, question, selected, memory.profile, memory.digest)
        row.update(prompt=prompt, reference_input_tokens=len(tokenizer()(prompt, truncation=False)['input_ids']))
        row['answer'] = call([{'role': 'user', 'content': prompt}]).strip()
        row['status'] = 'complete'
    except Exception as exc:
        last = row['stages'][-1] if row['stages'] else {}
        row.update(status=last.get('status', 'client_error'),
                   failure_stage=row['current_stage'], error_type=type(exc).__name__)
        if row['status'] == 'complete':
            row['status'] = 'client_error'
        row['diagnostic'] = failure_diagnostic(last) if last else {'category': 'method_or_input_error'}
    row['seconds'] = time.monotonic() - start
    (folder / f'attempt-{attempt}.json').write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf8')
    return row

def score(out, final, score_python):
    from run_lamp_formal import strict_metrics
    scores = {}
    deps = out / 'official-eval-deps'
    if not deps.exists():
        deps = ROOT / 'results/lamp-A-gpg-nex26-none-uncapped-20261127/official-eval-deps'
    for task in (1, 2, 3, 4, 5, 7):
        rows = [row for (t, _), row in final.items() if t == task]
        good = [r for r in rows if r['status'] == 'complete']
        report = dict(expected=len(rows), complete=len(good), statuses=dict(Counter(r['status'] for r in rows)))
        report['supplemental_strict_all_attempted'] = strict_metrics(task, rows)
        folder = out / 'scoring' / str(task)
        folder.mkdir(parents=True, exist_ok=True)
        for name, field in [('golds', 'gold'), ('predictions', 'answer')]:
            (folder / f'{name}.json').write_text(json.dumps({'task': f'LaMP_{task}',
                'golds': [{'id': r['id'], 'output': r[field]} for r in good]}, ensure_ascii=False), encoding='utf8')
        if good:
            command = [score_python, '-B', str(ROOT / 'upstream/LaMP/eval/eval_task.py'),
                '--golds_json', str(folder / 'golds.json'), '--preds_json', str(folder / 'predictions.json'),
                '--task_name', f'LaMP_{task}', '--output_file', str(folder / 'official.json')]
            score_env = dict(os.environ, USE_TORCH='1', USE_TF='0', USE_FLAX='0',
                HF_METRICS_CACHE=str(out / 'metrics-cache' / str(task)),
                TOKENIZERS_PARALLELISM='false')
            score_env['PYTHONPATH'] = str(deps) + os.pathsep + os.environ.get('PYTHONPATH', '')
            for attempt in range(1, 4):
                with (folder / 'official.log').open('w', encoding='utf8') as log:
                    code = subprocess.run(command, cwd=ROOT, stdout=log,
                        stderr=subprocess.STDOUT, env=score_env).returncode
                report['official_exit_code'] = code
                if code == 0:
                    break
                time.sleep(5)
            report['official_scoring_denominator'] = 'complete predictions only'
        scores[str(task)] = report
    (out / 'scores.json').write_text(json.dumps(scores, indent=2), encoding='utf8')
    return scores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--score-python', default=os.getenv('LAMP_SCORE_PYTHON', sys.executable))
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 10:
        parser.error('workers must be 1–10')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = [(task, q, gold) for task, rows in cohort() for q, gold in rows]
    assert len(work) == 1200
    if args.check_inputs:
        for task, question, _ in work:
            selected = retrieve(task, question)
            assert selected and pack(task, question, selected, 'synthetic profile', 'synthetic digest')
        print('INPUTS_VALID', len(work), flush=True)
        return
    os.environ['PA_BENCH_ALT_MODEL'] = MODEL
    os.environ['PA_BENCH_REUSE_HTTPS'] = '1'
    if not os.getenv('PA_BENCH_ALT_KEY'):
        raise RuntimeError('Nex2.6 credential must be injected into process environment')
    assert request_model('none') == MODEL
    config = dict(model=MODEL, reasoning_effort='none', preparation_effort='none', temperature=0,
        input_token_cap=None, profile_token_cap=None, output_token_cap=None, cumulative_token_cap=None,
        fallback=None, retriever='official BM25', k=4, count=1200, workers=args.workers,
        manifest_sha256=sha(MANIFEST), runner_sha256=sha(Path(__file__)), method='gpg-raw-plus-profile-uncapped',
        score_python=args.score_python)
    path = out / 'experiment.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != config:
        raise ValueError('Experiment configuration differs')
    path.write_text(json.dumps(config, indent=2), encoding='utf8')
    # A real endpoint gate prevents repeating an authentication/network failure across the cohort.
    probe = phase('Reply exactly OK.', 'none', 30, temperature=0)
    (out / 'probe.json').write_text(json.dumps(probe, indent=2), encoding='utf8')
    if probe['status'] != 'complete' or probe['answer'].strip() != 'OK':
        (out / 'status.json').write_text(json.dumps({'status': 'blocked_service', 'formal_started': 0,
            'probe_status': probe['status'], 'http_status': probe.get('http_status')}), encoding='utf8')
        raise SystemExit(2)
    expected = {(t, str(q['id'])) for t, q, _ in work}
    final = {}
    log = out / 'predictions.jsonl'
    if log.exists():
        for line in log.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            key = row['task'], row['id']
            assert key in expected
            final[key] = row
    def status(value):
        data = dict(status=value, saved=len(final), expected=1200,
            statuses=dict(Counter(r['status'] for r in final.values())), updated=time.time())
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps(data, indent=2), encoding='utf8')
        tmp.replace(out / 'status.json')
    status('running')
    for attempt in (1, 2):
        pending = [(t, q, g) for t, q, g in work if
            ((t, str(q['id'])) not in final if attempt == 1 else
             retryable(final.get((t, str(q['id'])), {}), final.get((t, str(q['id'])), {}).get('attempt', 1)))]
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(predict, t, q, g, out, attempt) for t, q, g in pending]
            for future in as_completed(futures):
                row = future.result()
                final[row['task'], row['id']] = row
                append(log, row)
                status('running')
                print(len(final), '/1200', row['task'], row['status'], flush=True)
    assert set(final) == expected
    status('scoring')
    scores = score(out, final, args.score_python)
    complete = all(r['status'] == 'complete' for r in final.values())
    scored = all(r.get('official_exit_code') == 0 for r in scores.values())
    status('complete' if complete and scored else 'incomplete')
    if not complete or not scored:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
