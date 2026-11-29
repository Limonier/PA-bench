"""No-echo credential launcher for the LaMP empty/raw baseline runner.

Run from an interactive terminal. The credential is passed only through the
child process environment; it is never written to disk or command arguments.
"""
import argparse
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'results/lamp-baselines-nex26-none-20261127')
    parser.add_argument('--arms', default='empty,raw')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--score-python',
                        default=str(ROOT / '.retrieval-venv/Scripts/python.exe'))
    args = parser.parse_args()
    out = args.out.resolve()
    launcher = out / 'launcher.json'
    if launcher.exists():
        raise SystemExit(f'{launcher} already exists; inspect it before starting again')
    if not sys.stdin.isatty():
        raise SystemExit('Interactive terminal required for hidden credential input')
    out.mkdir(parents=True, exist_ok=True)
    key = getpass.getpass('Authorized Nex 2.6 credential (hidden input): ').strip()
    if len(key) < 16:
        raise SystemExit('Invalid credential')
    env = dict(os.environ, PA_BENCH_ALT_KEY=key, PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',
               PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1',
               USE_TORCH='0', USE_TF='0', USE_FLAX='0')
    del key
    with (out / 'queue.log').open('a', encoding='utf8') as log, \
            (out / 'queue.err.log').open('a', encoding='utf8') as err:
        child = subprocess.Popen(
            [str(ROOT / '.retrieval-venv/Scripts/python.exe'), '-X', 'utf8', '-B',
             str(ROOT / 'scripts/run_lamp_baselines_nex26.py'),
             '--out', str(out), '--arms', args.arms,
             '--workers', str(args.workers), '--score-python', args.score_python],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY', None)
    launcher.write_text(json.dumps(
        {'pid': child.pid, 'started': time.time(), 'model': 'Nex-N2.6-W8A8',
         'effort': 'none', 'arms': [a.strip() for a in args.arms.split(',') if a.strip()],
         'workers': args.workers, 'count': 1200, 'input_token_cap': None,
         'retrieval': 'official BM25 k=4, or none for empty', 'https_reuse': True},
        indent=2), encoding='utf8')
    print('LAMP_BASELINE_STARTED', child.pid, flush=True)


if __name__ == '__main__':
    main()
