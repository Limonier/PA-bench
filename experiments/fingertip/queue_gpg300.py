"""Queue entry: finish the LaMP baselines, then run GPG on the frozen 300 tracks.

LaMP is resumed synchronously (only missing/failed rows are retried), because the
previous run was interrupted by a Windows file-lock race in its status writer.
GPG generation then uses the current FingerTip entry point (raw20 + native
profile, Nex-N2.6-W8A8 none, 10 API concurrency, 10 track workers), followed by
Qwen3.8-27B scoring. The credential comes from the secure launcher environment.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'experiments/fingertip/runtime.py'
LAMP_RUNNER = ROOT / 'scripts/run_lamp_baselines_nex26.py'
LAMP_PYTHON = ROOT / '.retrieval-venv/Scripts/python.exe'
OUT = ROOT / 'results/fingertip-gpg300-nex26-none-20261127'
QUEUE = ROOT / 'results/fingertip-gpg300-queue-20261127'
LAMP = ROOT / 'results/lamp-baselines-nex26-none-20261127'
MODEL = 'Nex-N2.6-W8A8'
JUDGE = 'Qwen3.8-27B'
LIMIT = 300


def write_status(**fields):
    QUEUE.mkdir(parents=True, exist_ok=True)
    path = QUEUE / 'status.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(updated=time.time(), **fields), ensure_ascii=False, indent=2),
                   encoding='utf8')
    tmp.replace(path)


def run(arguments, env, log_name):
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / log_name).open('a', encoding='utf8') as log:
        return subprocess.run(arguments, cwd=ROOT, env=env,
                              stdout=log, stderr=subprocess.STDOUT).returncode


def resume_lamp():
    if (LAMP / 'baseline_comparison.json').exists():
        return True
    print('LAMP_RESUME_START', flush=True)
    env = dict(os.environ, PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1',
               PA_BENCH_ALT_MODEL=MODEL)
    arguments = [str(LAMP_PYTHON), '-X', 'utf8', '-B', str(LAMP_RUNNER),
                 '--out', str(LAMP), '--arms', 'empty,raw', '--workers', '10',
                 '--score-python', str(LAMP_PYTHON)]
    for attempt in range(1, 4):
        print('LAMP_RESUME_ATTEMPT', attempt, flush=True)
        run(arguments, env, 'lamp_resume.log')
        if (LAMP / 'baseline_comparison.json').exists():
            return True
        time.sleep(60)
    return False


def gpg_complete():
    path = OUT / 'predictions.jsonl'
    if not path.exists():
        return 0
    latest = {}
    for line in path.read_text(encoding='utf8').splitlines():
        if line:
            row = json.loads(line)
            latest[row['id']] = row
    return sum(row['status'] == 'complete' for row in latest.values())


def main():
    if not os.getenv('PA_BENCH_ALT_KEY'):
        raise RuntimeError('Authorized credential must be injected by the secure launcher')
    QUEUE.mkdir(parents=True, exist_ok=True)
    print('GPG_QUEUE_READY', flush=True)

    write_status(status='resuming_lamp', lamp_ready=False, output=str(OUT),
                 model=MODEL, limit=LIMIT, api_concurrency=10, track_workers=10)
    if not resume_lamp():
        write_status(status='lamp_resume_failed', output=str(OUT))
        raise SystemExit(2)
    print('LAMP_FINISHED_STARTING_GPG', flush=True)

    base = dict(os.environ, PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1')
    generation = ['--method', 'gpg', '--limit', str(LIMIT),
                  '--api-concurrency', '10', '--track-workers', '10',
                  '--output', str(OUT)]
    if (OUT / 'experiment.json').exists():
        generation.append('--resume')
    write_status(status='generating', output=str(OUT), model=MODEL, limit=LIMIT,
                 api_concurrency=10, track_workers=10)
    env = dict(base, PA_BENCH_ALT_MODEL=MODEL)
    width = [str(sys.executable), '-E', '-X', 'utf8', '-B', str(RUNTIME)]
    for attempt in range(1, 4):
        if attempt > 1 and '--resume' not in generation:
            generation.append('--resume')
        print('GPG_GENERATION_ATTEMPT', attempt, flush=True)
        run(width + generation, env, 'generation.log')
        done = gpg_complete()
        print('GPG_GENERATION_PROGRESS', done, 'of', LIMIT, flush=True)
        if done >= LIMIT:
            break
        time.sleep(30)
    if gpg_complete() < LIMIT:
        write_status(status='generation_incomplete', completed=gpg_complete(),
                     output=str(OUT))
        raise SystemExit(2)
    print('GPG_GENERATION_COMPLETE', flush=True)

    write_status(status='scoring', output=str(OUT), model=MODEL, judge=JUDGE, limit=LIMIT)
    env = dict(base, PA_BENCH_ALT_MODEL=JUDGE)
    code = 1
    for attempt in range(1, 4):
        print('GPG_SCORING_ATTEMPT', attempt, flush=True)
        code = run(width + ['--score', '--output', str(OUT), '--api-concurrency', '10'],
                   env, 'scoring.log')
        if code == 0:
            break
        time.sleep(60)
    if code:
        write_status(status='scoring_failed', output=str(OUT))
        raise SystemExit(2)
    write_status(status='complete', output=str(OUT), model=MODEL, judge=JUDGE, limit=LIMIT)
    print('GPG_QUEUE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
