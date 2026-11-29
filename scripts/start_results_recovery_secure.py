"""No-echo launcher for the LaMP + GPG results recovery run.

Retries the 10 LaMP transport failures, scores the LaMP baselines with the
official evaluator, retries the 19 stalled GPG tracks at low concurrency, and
scores GPG with Qwen3.8-27B. The credential is passed only via environment.
"""
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'results/fingertip-gpg300-queue-20261127'
PYTHON = ROOT / '.fingertip-venv/Scripts/python.exe'


def main():
    launcher = QUEUE / 'recovery-launcher.json'
    if launcher.exists():
        raise SystemExit(f'{launcher} already exists; inspect it before starting again')
    if not sys.stdin.isatty():
        raise SystemExit('Interactive terminal required for hidden credential input')
    QUEUE.mkdir(parents=True, exist_ok=True)
    key = getpass.getpass('Authorized Nex 2.6 / Qwen credential (hidden input): ').strip()
    if len(key) < 16:
        raise SystemExit('Invalid credential')
    env = dict(os.environ, PA_BENCH_ALT_KEY=key, PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1')
    del key
    with (QUEUE / 'recovery.log').open('a', encoding='utf8') as log, \
            (QUEUE / 'recovery.err.log').open('a', encoding='utf8') as err:
        child = subprocess.Popen(
            [str(PYTHON), '-E', '-X', 'utf8', '-B',
             str(ROOT / 'experiments/fingertip/recover_incomplete.py')],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY', None)
    launcher.write_text(json.dumps(
        {'pid': child.pid, 'started': time.time(), 'model': 'Nex-N2.6-W8A8',
         'judge': 'Qwen3.8-27B', 'lamp_arms': ['empty', 'raw'],
         'gpg_limit': 300, 'gpg_concurrency': 2,
         'steps': 'retry LaMP failures, score LaMP, retry GPG at low concurrency, score GPG'},
        indent=2), encoding='utf8')
    print('RESULTS_RECOVERY_STARTED', child.pid, flush=True)


if __name__ == '__main__':
    main()
