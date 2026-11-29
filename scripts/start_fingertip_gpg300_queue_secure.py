"""No-echo launcher for the queued FingerTip GPG 300-track experiment.

The credential is entered interactively and passed only through the child
environment. The queue waits for the LaMP baselines, then runs GPG with
Nex-N2.6-W8A8 and scores with Qwen3.8-27B.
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
    launcher = QUEUE / 'launcher.json'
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
    with (QUEUE / 'queue.log').open('a', encoding='utf8') as log, \
            (QUEUE / 'queue.err.log').open('a', encoding='utf8') as err:
        child = subprocess.Popen(
            [str(PYTHON), '-E', '-X', 'utf8', '-B',
             str(ROOT / 'experiments/fingertip/queue_gpg300.py')],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY', None)
    launcher.write_text(json.dumps(
        {'pid': child.pid, 'started': time.time(), 'model': 'Nex-N2.6-W8A8',
         'judge': 'Qwen3.8-27B', 'limit': 300, 'api_concurrency': 10,
         'track_workers': 10, 'input_protocol': 'raw20 plus native uncapped memory',
         'first_step': 'resume LaMP empty/raw baseline, then GPG'},
        indent=2), encoding='utf8')
    print('FINGERTIP_GPG_QUEUE_STARTED', child.pid, flush=True)


if __name__ == '__main__':
    main()
