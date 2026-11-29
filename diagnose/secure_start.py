"""Interactive no-echo credential entry; run and score isolated P0."""
import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE/'runs/p0-20261127')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE/'runs') or out == HERE/'runs':
        raise ValueError('P0 output must be below diagnose/runs')
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive no-echo terminal required')
    out.mkdir(parents=True, exist_ok=True)
    lock = out/'active.lock'
    try:
        with lock.open('x', encoding='utf8') as f:
            json.dump({'pid': os.getpid()}, f)
    except FileExistsError:
        raise RuntimeError('P0 launcher already active; inspect active.lock before resuming')
    try:
        warnings.filterwarnings('error', category=getpass.GetPassWarning)
        key = getpass.getpass('Authorized Nex 2.6 credential (hidden input): ').strip()
        if not key:
            raise ValueError('Missing credential')
        env = dict(os.environ, PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8', PA_BENCH_ALT_KEY=key,
                   PYTHONUTF8='1', PA_BENCH_REUSE_HTTPS='1')
        del key
        print(f'Generating P0; logs: {out / "generation.log"}', flush=True)
        with (out/'generation.log').open('a', encoding='utf8') as log:
            subprocess.run([sys.executable, '-B', '-u', str(HERE/'run_p0.py'),
                            '--out', str(out), '--workers', str(args.workers)],
                           cwd=HERE.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        env.pop('PA_BENCH_ALT_KEY')
        env.pop('PA_BENCH_ALT_MODEL')
        print(f'Scoring P0; logs: {out / "scoring.log"}', flush=True)
        with (out/'scoring.log').open('a', encoding='utf8') as log:
            subprocess.run([sys.executable, '-B', '-u', str(HERE/'score_p0.py'),
                            '--out', str(out), '--workers', str(args.workers)],
                           cwd=HERE.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'P0 complete: {out / "paired_summary.json"}', flush=True)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
