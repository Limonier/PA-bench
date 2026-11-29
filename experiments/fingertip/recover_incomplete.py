"""Finish the LaMP baselines and recover the incomplete GPG tracks.

One credential entry drives both phases: a Nex2.6 probe gates the run, LaMP
retries its transport failures and scores with the official evaluator, GPG
retries the stalled tracks at low concurrency, and Qwen judges every valid
answer. HTTP 403 aborts immediately as a credential problem instead of burning
retry rounds. Failures are reported in recovery-status.json.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
RUNTIME = ROOT / 'experiments/fingertip/runtime.py'
LAMP_RUNNER = ROOT / 'scripts/run_lamp_baselines_nex26.py'
LAMP_PYTHON = ROOT / '.retrieval-venv/Scripts/python.exe'
LAMP = ROOT / 'results/lamp-baselines-nex26-none-20261127'
OUT = ROOT / 'results/fingertip-gpg300-nex26-none-20261127'
QUEUE = ROOT / 'results/fingertip-gpg300-queue-20261127'
MODEL = 'Nex-N2.6-W8A8'
JUDGE = 'Qwen3.8-27B'


def write_status(**fields):
    QUEUE.mkdir(parents=True, exist_ok=True)
    path = QUEUE / 'recovery-status.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(updated=time.time(), **fields), ensure_ascii=False, indent=2),
                   encoding='utf8')
    tmp.replace(path)


def run(arguments, env, log_name):
    with (QUEUE / log_name).open('a', encoding='utf8') as log:
        return subprocess.run(arguments, cwd=ROOT, env=env,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def latest_rows(path):
    rows = {}
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf8').splitlines():
        if line:
            row = json.loads(line)
            previous = rows.get(row['id'])
            if previous is None or row.get('attempt', 0) >= previous.get('attempt', 0):
                rows[row['id']] = row
    return rows


def has_403(value):
    if isinstance(value, dict):
        if value.get('http_status') == 403:
            return True
        return any(has_403(item) for item in value.values())
    if isinstance(value, list):
        return any(has_403(item) for item in value)
    return False


def gpg_complete():
    return sum(row['status'] == 'complete'
               for row in latest_rows(OUT / 'predictions.jsonl').values())


def gpg_forbidden():
    rows = latest_rows(OUT / 'predictions.jsonl')
    return any(row['status'] != 'complete' and has_403(row) for row in rows.values())


def judge_forbidden():
    rows = latest_rows(OUT / 'sr1-items.jsonl')
    return any(row.get('status') != 'complete' and has_403(row) for row in rows.values())


def lamp_failures():
    failures = {}
    for arm in ('empty', 'raw'):
        rows = latest_rows(LAMP / arm / 'predictions.jsonl')
        failures[arm] = sorted(row['id'] for row in rows.values() if row['status'] != 'complete')
    return failures


def lamp_complete():
    counts = {}
    for arm in ('empty', 'raw'):
        rows = latest_rows(LAMP / arm / 'predictions.jsonl')
        counts[arm] = sum(row['status'] == 'complete' for row in rows.values())
    return counts


def wait_for_service():
    from timed_nex import phase
    os.environ['PA_BENCH_ALT_MODEL'] = MODEL
    for attempt in range(1, 31):
        write_status(status='waiting_for_service', attempt=attempt)
        try:
            row = phase('Reply exactly OK.', 'none', 30, temperature=0)
        except Exception as exc:
            row = {'status': type(exc).__name__, 'error': str(exc)}
        if row.get('status') == 'complete' and str(row.get('answer', '')).strip() == 'OK':
            return True
        if row.get('http_status') == 403:
            write_status(status='credential_rejected', http_status=403,
                         error=row.get('error'))
            return False
        print('SERVICE_PROBE', attempt, row.get('status'), row.get('http_status'), flush=True)
        time.sleep(60)
    write_status(status='service_unavailable')
    return False


def main():
    if not os.getenv('PA_BENCH_ALT_KEY'):
        raise RuntimeError('Authorized credential must be injected by the secure launcher')
    QUEUE.mkdir(parents=True, exist_ok=True)
    base = dict(os.environ, PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1')
    print('RECOVERY_READY', flush=True)

    if not wait_for_service():
        print('SERVICE_NOT_READY', flush=True)
        return

    gpg_only = '--gpg-only' in sys.argv
    if gpg_only:
        lamp_counts = lamp_complete()
        lamp_ok = all(count == 1200 for count in lamp_counts.values()) and \
            (LAMP / 'baseline_comparison.json').exists()
    else:
        write_status(status='lamp_recovery', lamp_failures=lamp_failures())
        lamp_env = dict(base, PA_BENCH_ALT_MODEL=MODEL)
        for lamp_round in range(1, 7):
            run([str(LAMP_PYTHON), '-X', 'utf8', '-B', str(LAMP_RUNNER), '--out', str(LAMP),
                 '--arms', 'empty,raw', '--workers', '10', '--score-python', str(LAMP_PYTHON),
                 '--retry-all'], lamp_env, 'lamp_recovery.log')
            counts = lamp_complete()
            print('LAMP_RECOVERY_ROUND', lamp_round, counts, flush=True)
            if all(count == 1200 for count in counts.values()):
                break
            time.sleep(60)
        lamp_counts = lamp_complete()
        lamp_ok = all(count == 1200 for count in lamp_counts.values()) and \
            (LAMP / 'baseline_comparison.json').exists()
        print('LAMP_RECOVERY_DONE', lamp_ok, lamp_counts, flush=True)

    width = [str(sys.executable), '-E', '-X', 'utf8', '-B', str(RUNTIME)]
    for round_number in range(1, 21):
        write_status(status='gpg_recovery', round=round_number, complete=gpg_complete(),
                     lamp_ok=lamp_ok, lamp_counts=lamp_counts, lamp_failures=lamp_failures())
        command = width + ['--method', 'gpg', '--limit', '300',
                           '--api-concurrency', '2', '--track-workers', '2',
                           '--output', str(OUT), '--resume', '--retry-incomplete',
                           '--upgrade-recovery']
        run(command, dict(base, PA_BENCH_ALT_MODEL=MODEL), 'gpg_recovery.log')
        done = gpg_complete()
        print('GPG_RECOVERY_ROUND', round_number, done, flush=True)
        if done >= 300:
            break
        if gpg_forbidden():
            write_status(status='credential_rejected', stage='gpg_generation',
                         http_status=403, complete=done)
            return
        time.sleep(30)
    gpg_done = gpg_complete()

    # A rejected credential marks every judge row as a non-retryable 403.
    # Preserve those rows for audit and let the next scoring pass start clean.
    judge_path = OUT / 'sr1-items.jsonl'
    if judge_path.exists() and judge_forbidden():
        stamp = int(time.time())
        judge_path.replace(OUT / f'sr1-items.forbidden-{stamp}.jsonl')
        scores_path = OUT / 'scores.json'
        if scores_path.exists():
            scores_path.replace(OUT / f'scores.forbidden-{stamp}.json')

    write_status(status='gpg_scoring', complete=gpg_done, lamp_ok=lamp_ok)
    report = None
    for score_round in range(1, 7):
        run(width + ['--score', '--output', str(OUT), '--api-concurrency', '10'],
            dict(base, PA_BENCH_ALT_MODEL=JUDGE), 'gpg_scoring.log')
        path = OUT / 'scores.json'
        if path.exists():
            report = json.loads(path.read_text(encoding='utf8'))
            print('GPG_SCORING_ROUND', score_round, report.get('valid_predictions'),
                  report.get('SR1_judged'), flush=True)
            if report.get('valid_predictions') == 300 and report.get('SR1_judged') == 300:
                break
        if judge_forbidden():
            write_status(status='credential_rejected', stage='gpg_scoring',
                         http_status=403, report=report)
            return
        time.sleep(60)

    lamp_scores = {}
    for arm in ('empty', 'raw'):
        path = LAMP / arm / 'scores.json'
        lamp_scores[arm] = json.loads(path.read_text(encoding='utf8')) if path.exists() else None
    judged_ok = bool(report and report.get('SR1_judged') == 300)
    finished = gpg_done == 300 and judged_ok and (lamp_ok or gpg_only)
    write_status(status='complete' if finished else 'incomplete', lamp_ok=lamp_ok,
                 lamp_counts=lamp_counts, lamp_failures=lamp_failures(),
                 gpg_complete=gpg_done, gpg_scores=report, lamp_scores=lamp_scores)
    print('RECOVERY_COMPLETE' if finished else 'RECOVERY_INCOMPLETE', flush=True)


if __name__ == '__main__':
    main()
