"""Hidden-input launcher for the Nex 2.6 zero-content stall probe."""
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/nex-stall-probe-20261129'
PYTHON = ROOT / '.fingertip-venv/Scripts/python.exe'


def main():
    guard = OUT / 'probe-launcher.json'
    if guard.exists():
        raise SystemExit(f'{guard} already exists; inspect it before starting again')
    if not sys.stdin.isatty():
        raise SystemExit('Interactive terminal required for hidden credential input')
    key = getpass.getpass('Authorized Nex 2.6 credential (hidden input): ').strip()
    if len(key) < 16:
        raise SystemExit('Invalid credential')
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PA_BENCH_ALT_KEY=key, PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',
               PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1')
    del key
    with (OUT / 'probe.log').open('a', encoding='utf8') as log, \
            (OUT / 'probe.err.log').open('a', encoding='utf8') as err:
        child = subprocess.Popen(
            [str(PYTHON), '-X', 'utf8', '-B', str(ROOT / 'scripts/nex_stall_probe.py'),
             '--out', str(OUT), '--reps', '3'],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY', None)
    guard.write_text(json.dumps({'pid': child.pid, 'started': time.time(),
                                 'groups': ['short', 'len_2000', 'len_8000', 'len_32000',
                                            'len_64000', 'replay_721209', 'replay_82341',
                                            'empty_721209', 'empty_82341', 'concurrent_82341']},
                                indent=2), encoding='utf8')
    print('STALL_PROBE_STARTED', child.pid, flush=True)


if __name__ == '__main__':
    main()
