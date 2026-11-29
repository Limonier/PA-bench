"""No-echo launcher for the final retry of the two stalled LaMP raw rows.

The credential cannot be embedded in an agent shell command, so this launcher
reads it with hidden input, runs the existing baseline runner with --retry-all,
and logs to the baseline result directory. It also re-scores both arms.
"""
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAMP = ROOT / 'results/lamp-baselines-nex26-none-20261127'
PYTHON = ROOT / '.retrieval-venv/Scripts/python.exe'


def main():
    launcher = LAMP / 'final-retry-launcher.json'
    if launcher.exists():
        raise SystemExit(f'{launcher} already exists; inspect it before starting again')
    if not sys.stdin.isatty():
        raise SystemExit('Interactive terminal required for hidden credential input')
    key = getpass.getpass('Authorized Nex 2.6 credential (hidden input): ').strip()
    if len(key) < 16:
        raise SystemExit('Invalid credential')
    env = dict(os.environ, PA_BENCH_ALT_KEY=key, PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1')
    del key
    with (LAMP / 'final_retry.log').open('a', encoding='utf8') as log, \
            (LAMP / 'final_retry.err.log').open('a', encoding='utf8') as err:
        child = subprocess.Popen(
            [str(PYTHON), '-X', 'utf8', '-B',
             str(ROOT / 'scripts/run_lamp_baselines_nex26.py'),
             '--out', str(LAMP), '--arms', 'empty,raw', '--workers', '10',
             '--score-python', str(PYTHON), '--retry-all', '--max-attempts', '10'],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY', None)
    launcher.write_text(json.dumps({'pid': child.pid, 'started': time.time(),
                                    'task': 'LaMP raw final retry', 'arms': ['empty', 'raw']},
                                   indent=2), encoding='utf8')
    print('LAMP_FINAL_RETRY_STARTED', child.pid, flush=True)


if __name__ == '__main__':
    main()
