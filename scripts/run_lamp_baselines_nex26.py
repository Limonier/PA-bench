"""LaMP non-personalized and raw-history baselines on the frozen 1200-question cohort.

Arms
  empty  official task input only, no profile (non-personalized lower bound)
  raw    official IPA prompt over BM25 top-k raw profile items, no compression

The cohort, BM25 ranking, task templates and model policy match the completed
GPG-uncapped run, so the arms differ only in the evidence given to the model.
"""
import os
os.environ.setdefault('USE_TORCH', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from run_lamp_gpg512 import ROOT, MANIFEST, K, cohort, retrieve, sha
from run_lamp_a_nex26 import MODEL, UncappedTokenizer, score
from official_lamp_inputs import tokenizer, scope
from lamp_bm25 import template_names
from timed_nex import phase, failure_diagnostic, request_model
from track_retry import retryable, connection_failure

ARMS = ('empty', 'raw')
TASKS = (1, 2, 3, 4, 5, 7)
METRICS = {1: ('accuracy',), 2: ('accuracy', 'f1'), 3: ('MAE', 'RMSE'),
           4: ('rouge-1', 'rouge-L'), 5: ('rouge-1', 'rouge-L'), 7: ('rouge-1', 'rouge-L')}
LOWER_IS_BETTER = {'MAE', 'RMSE'}
LOCK = Lock()


def append(path, row):
    with LOCK, path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def build_prompt(task, question, arm):
    """Empty keeps the official input; raw invokes the exact upstream formatter."""
    if arm == 'empty':
        return question['input'], {'history_count': 0, 'history_ids': []}
    selected = retrieve(task, question)
    if not selected:
        raise ValueError('No historical records')
    text = scope[template_names[task]](question['input'], selected, 512,
                                       UncappedTokenizer(tokenizer()))
    if text == question['input']:
        raise ValueError('Official formatter fell back to the no-history input')
    return text, {'history_count': len(selected),
                  'history_ids': [str(item.get('id', '')) for item in selected]}


def generate(messages):
    # Effort none matches the GPG run; no generation cap is applied.
    return phase(None, 'none', None, messages=messages, temperature=0)


def predict(task, question, gold, arm, out, attempt, request=generate):
    start = time.monotonic()
    row = dict(task=task, id=str(question['id']), arm=arm, gold=gold, attempt=attempt,
               status='running', answer='', model=MODEL)
    folder = out / 'tracks' / str(task) / str(question['id'])
    folder.mkdir(parents=True, exist_ok=True)
    try:
        prompt, meta = build_prompt(task, question, arm)
        row.update(meta)
        row['prompt'] = prompt
        row['reference_input_tokens'] = len(tokenizer()(prompt, truncation=False)['input_ids'])
        append(out / 'calls.jsonl', dict(task=task, id=row['id'], arm=arm, attempt=attempt,
                                         event='start', time=time.time()))
        response = request([{'role': 'user', 'content': prompt}])
        append(out / 'calls.jsonl', dict(task=task, id=row['id'], arm=arm, attempt=attempt,
                                         event='end', status=response['status'],
                                         usage=response.get('usage'), seconds=response['seconds'],
                                         time=time.time()))
        row['raw'] = response
        if response['status'] != 'complete' or not (response.get('answer') or '').strip():
            raise RuntimeError('Model call did not complete')
        row['answer'] = response['answer'].strip()
        row['status'] = 'complete'
    except Exception as exc:
        last = row.get('raw') or {}
        row['status'] = last.get('status', 'client_error')
        if row['status'] == 'complete':
            row['status'] = 'client_error'
        row['error'] = f'{type(exc).__name__}: {str(exc)[:250]}'
        row['diagnostic'] = failure_diagnostic(last) if last else {'category': 'method_or_input_error'}
    row['seconds'] = time.monotonic() - start
    (folder / f'attempt-{attempt}.json').write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding='utf8')
    return row


def run_arm(arm, out, workers, score_python, retry_all=False, max_attempts=6):
    out.mkdir(parents=True, exist_ok=True)
    work = [(task, question, gold) for task, rows in cohort() for question, gold in rows]
    if len(work) != 1200:
        raise ValueError(f'Cohort size is {len(work)}, expected 1200')
    config = dict(arm=arm, model=MODEL, reasoning_effort='none', temperature=0,
                  input_token_cap=None, output_token_cap=None, fallback=None,
                  retriever='none' if arm == 'empty' else 'official BM25',
                  k=0 if arm == 'empty' else K, count=1200, workers=workers,
                  manifest_sha256=sha(MANIFEST), runner_sha256=sha(Path(__file__)),
                  method='empty' if arm == 'empty' else 'raw-history-bm25-uncapped',
                  score_python=score_python)
    config_path = out / 'experiment.json'
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding='utf8'))
        old = {k: v for k, v in existing.items() if k != 'runner_sha256'}
        new = {k: v for k, v in config.items() if k != 'runner_sha256'}
        if old != new:
            raise ValueError(f'{arm}: experiment configuration differs')
    config_path.write_text(json.dumps(config, indent=2), encoding='utf8')

    expected = {(task, str(question['id'])) for task, question, _ in work}
    final = {}
    log = out / 'predictions.jsonl'
    if log.exists():
        for line in log.read_text(encoding='utf8').splitlines():
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (row['task'], row['id'])
            if key not in expected:
                raise ValueError(f'{arm}: unmapped saved prediction {key}')
            previous = final.get(key)
            if previous is None or row.get('attempt', 0) >= previous.get('attempt', 0):
                final[key] = row

    def status(value):
        data = dict(arm=arm, status=value, saved=len(final), expected=1200,
                    statuses=dict(Counter(r['status'] for r in final.values())),
                    updated=time.time())
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps(data, indent=2), encoding='utf8')
        target = out / 'status.json'
        for _ in range(20):
            try:
                tmp.replace(target)
                return
            except PermissionError:
                time.sleep(0.1)
        target.write_text(json.dumps(data, indent=2), encoding='utf8')
        tmp.unlink(missing_ok=True)

    status('running')
    for attempt in range(1, (max_attempts if retry_all else 3) + 1):
        pending = []
        for task, question, gold in work:
            key = (task, str(question['id']))
            row = final.get(key)
            if row is None:
                if attempt == 1:
                    pending.append((task, question, gold))
                continue
            if attempt == 1 or row['status'] == 'complete':
                continue
            if row.get('attempt', 1) >= attempt:
                continue
            if row.get('attempt', 1) == 1:
                if retryable(row, 1):
                    pending.append((task, question, gold))
            elif connection_failure(row):
                pending.append((task, question, gold))
        if not pending:
            continue
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(predict, t, q, g, arm, out, attempt) for t, q, g in pending]
            for future in as_completed(futures):
                row = future.result()
                final[row['task'], row['id']] = row
                append(log, row)
                status('running')
                print(arm, len(final), '/1200', row['task'], row['status'], flush=True)
    missing = expected - set(final)
    if missing:
        raise RuntimeError(f'{arm}: {len(missing)} questions never produced a row')
    status('scoring')
    scores = score(out, final, score_python)
    complete = all(row['status'] == 'complete' for row in final.values())
    scored = all(report.get('official_exit_code') == 0 for report in scores.values())
    status('complete' if complete and scored else 'incomplete')
    return final, scores


def usage_summary(out):
    rows = [json.loads(line) for line in
            (out / 'predictions.jsonl').read_text(encoding='utf8').splitlines() if line]
    usage = [((row.get('raw') or {}).get('usage') or {}) for row in rows]
    return {'questions': len(rows),
            'complete': sum(row['status'] == 'complete' for row in rows),
            'prompt_tokens': sum(u.get('prompt_tokens') or 0 for u in usage),
            'completion_tokens': sum(u.get('completion_tokens') or 0 for u in usage),
            'wall_seconds': round(sum(row.get('seconds') or 0 for row in rows), 3),
            'mean_seconds': round(sum(row.get('seconds') or 0 for row in rows) / len(rows), 3)
            if rows else None}


def arm_table(out):
    scores = json.loads((out / 'scores.json').read_text(encoding='utf8'))
    table = {}
    for task in TASKS:
        official = {}
        path = out / 'scoring' / str(task) / 'official.json'
        if path.exists():
            official = json.loads(path.read_text(encoding='utf8'))
        report = scores.get(str(task), {})
        table[str(task)] = {'expected': report.get('expected'),
                            'complete': report.get('complete'),
                            'official_exit_code': report.get('official_exit_code'),
                            'metrics': official}
    return table


def summarize(root, arms, reference_dir):
    tables = {}
    for arm in arms:
        tables[arm] = arm_table(root / arm)
        tables[arm]['usage'] = usage_summary(root / arm)
    if reference_dir and (Path(reference_dir) / 'scores.json').exists():
        tables['gpg_reference'] = arm_table(Path(reference_dir))
    comparison = {}
    for task in TASKS:
        row = {name: table.get(str(task), {}).get('metrics', {}) for name, table in tables.items()}
        for metric in METRICS[task]:
            empty = row.get('empty', {}).get(metric)
            for name in ('raw', 'gpg_reference'):
                value = row.get(name, {}).get(metric)
                if value is None or empty is None:
                    continue
                delta = value - empty
                row.setdefault('delta_vs_empty', {})[f'{name}:{metric}'] = {
                    'delta': delta,
                    'improved': delta < 0 if metric in LOWER_IS_BETTER else delta > 0}
        comparison[str(task)] = row
    report = dict(arms=tables, per_task=comparison,
                  manifest_sha256=sha(MANIFEST), created=time.time())
    path = root / 'baseline_comparison.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', default=','.join(ARMS))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--score-python', default=os.getenv('LAMP_SCORE_PYTHON', sys.executable))
    parser.add_argument('--reference', type=Path,
                        default=ROOT / 'results/lamp-A-gpg-nex26-none-uncapped-20261127')
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--retry-all', action='store_true')
    parser.add_argument('--max-attempts', type=int, default=6)
    args = parser.parse_args()
    arms = [arm.strip() for arm in args.arms.split(',') if arm.strip()]
    if not arms or any(arm not in ARMS for arm in arms):
        parser.error(f'arms must be a subset of {ARMS}')
    if not 1 <= args.workers <= 10:
        parser.error('workers must be 1-10')
    out = args.out.resolve()

    if args.check_inputs:
        work = [(task, question) for task, rows in cohort() for question, _ in rows]
        for arm in arms:
            for task in TASKS:
                prompts = [build_prompt(task, q, arm)[0] for t, q in work if t == task]
                tokens = [len(tokenizer()(prompt, truncation=False)['input_ids'])
                          for prompt in prompts]
                print(f'{arm} task={task} questions={len(prompts)} '
                      f'mean_tokens={sum(tokens) / len(tokens):.1f} max_tokens={max(tokens)}')
        print('INPUTS_VALID', 1200 * len(arms))
        return

    if args.score_only:
        for arm in arms:
            arm_out = out / arm
            rows = [json.loads(line) for line in
                    (arm_out / 'predictions.jsonl').read_text(encoding='utf8').splitlines()
                    if line]
            final = {(row['task'], row['id']): row for row in rows}
            if len(final) != 1200:
                raise RuntimeError(f'{arm}: saved predictions {len(final)}, expected 1200')
            score(arm_out, final, args.score_python)
        print('SUMMARY', summarize(out, arms, args.reference), flush=True)
        return

    os.environ['PA_BENCH_ALT_MODEL'] = MODEL
    os.environ['PA_BENCH_REUSE_HTTPS'] = '1'
    if not os.getenv('PA_BENCH_ALT_KEY'):
        raise RuntimeError('Inject the authorized Nex 2.6 credential into the process environment')
    if request_model('none') != MODEL:
        raise RuntimeError('PA_BENCH_ALT_MODEL does not select Nex-N2.6-W8A8')
    out.mkdir(parents=True, exist_ok=True)
    probe = phase('Reply exactly OK.', 'none', 30, temperature=0)
    (out / 'probe.json').write_text(json.dumps(probe, indent=2), encoding='utf8')
    if probe['status'] != 'complete' or probe['answer'].strip() != 'OK':
        (out / 'status.json').write_text(json.dumps(
            {'status': 'blocked_service', 'probe_status': probe['status'],
             'http_status': probe.get('http_status')}), encoding='utf8')
        raise SystemExit(2)

    for arm in arms:
        print('ARM_START', arm, flush=True)
        run_arm(arm, out / arm, args.workers, args.score_python, args.retry_all,
                args.max_attempts)
        print('ARM_COMPLETE', arm, flush=True)
    print('SUMMARY', summarize(out, arms, args.reference), flush=True)


if __name__ == '__main__':
    main()
