"""Pass a no-echo credential to the authorized experiment through its environment."""
import argparse
import ctypes
from ctypes import wintypes
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--resume', action='store_true')
parser.add_argument('--completion', action='store_true')
parser.add_argument('--fingertip', action='store_true')
parser.add_argument('--memory-pilot5', action='store_true')
parser.add_argument('--after-baseline', action='store_true')
parser.add_argument('--score-fingertip', action='store_true')
parser.add_argument('--score-pilot5', action='store_true')
args = parser.parse_args()
out = ROOT / 'results/mega-three-baselines-nex26-none-20261127'
if args.completion:
    out = out / 'completion-8-tracks'
if args.fingertip:
    out = ROOT / 'results/fingertip-B-raw300-nex26-none-random-20261127'
if args.score_fingertip:
    out = ROOT / 'results/fingertip-B-raw300-nex26-none-random-20261127'
if args.score_pilot5:
    out = ROOT/'results/fingertip-memory-pilot5-after-baseline-20261127/judge-worker'
if args.memory_pilot5:
    out = ROOT / 'results/fingertip-memory-pilot5-20261127'
    if args.after_baseline:
        out = ROOT / 'results/fingertip-memory-pilot5-after-baseline-20261127'
previous = None
if (out / 'launcher.json').exists():
    if not args.resume:
        raise RuntimeError('A launcher already exists; inspect before starting again')
    previous = json.loads((out / 'launcher.json').read_text(encoding='utf8'))
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, previous['pid'])
    if handle:
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(wintypes.HANDLE(handle), ctypes.byref(code)):
                raise RuntimeError('Unable to verify previous queue status')
            if code.value == 259:
                raise RuntimeError('Previous queue is still active')
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
if not sys.stdin.isatty():
    raise RuntimeError('No-echo terminal required')
warnings.filterwarnings('error', category=getpass.GetPassWarning)
print('SECURE_INPUT_READY', flush=True)
key = getpass.getpass('Authorized model credential: ')
if len(key.strip()) < 16:
    raise ValueError('Invalid credential')
env = dict(os.environ, PA_BENCH_ALT_KEY=key.strip(), PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',
    PA_BENCH_REUSE_HTTPS='1', PYTHONUTF8='1', USE_TORCH='0', USE_TF='0', USE_FLAX='0',
    VITA_DIAGNOSTIC_2048='0', PYTHONPATH=os.pathsep.join([
        str(ROOT / '.retrieval-venv/Lib/site-packages'),
        str(ROOT / 'digital_twin_methods/.deps')]))
out.mkdir(parents=True, exist_ok=True)
if args.memory_pilot5:
    env.update(USE_TORCH='1',PYTHONPATH='')
    executable=ROOT/'.fingertip-venv/Scripts/python.exe'
    entry=ROOT/'experiments/fingertip'/('queue_pilot5.py' if args.after_baseline else 'pilot5.py')
else:
    executable=ROOT/'.retrieval-venv/Scripts/python.exe'
    entry=ROOT/'scripts'/('run_fingertip_b_nex26_random300.py' if args.fingertip else 'complete_mega_failed_tracks.py' if args.completion else 'queue_mega_three_baselines.py')
extra=[]
if args.score_fingertip:
    env.update(USE_TORCH='1',PYTHONPATH='',PA_BENCH_ALT_MODEL='Qwen3.8-27B')
    executable=ROOT/'.fingertip-venv/Scripts/python.exe'
    entry=ROOT/'scripts/run_fingertip_b_nex26_random300.py'
    extra=['--score']
if args.score_pilot5:
    env.update(USE_TORCH='1',PYTHONPATH='',PA_BENCH_ALT_MODEL='Qwen3.8-27B')
    executable=ROOT/'.fingertip-venv/Scripts/python.exe'
    entry=ROOT/'experiments/fingertip/score_pilot5.py'
    extra=[]
with (out / 'queue.log').open('a', encoding='utf8') as log, (out / 'queue.err.log').open('a', encoding='utf8') as err:
    child = subprocess.Popen([str(executable), '-X', 'utf8', '-B',str(entry),*extra], cwd=ROOT, env=env,
        stdin=subprocess.DEVNULL, stdout=log, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
env.pop('PA_BENCH_ALT_KEY')
del key
if previous:
    with (out / 'launcher_history.jsonl').open('a', encoding='utf8') as history:
        history.write(json.dumps(previous)+'\n')
(out / 'launcher.json').write_text(json.dumps({'pid':child.pid,'started':time.time(),
    'model':'Nex-N2.6-W8A8','effort':'none','workers':10,'methods':['empty','direct','bm25'],
    'batches':[2,98],'total_users':100,'history_count':60,'answer_token_cap':None,
    'retrieval_token_cap':None,'https_reuse':True,'completion_only':args.completion,'fingertip':args.fingertip}, indent=2), encoding='utf8')
print('MEGA_QUEUE_STARTED', child.pid, flush=True)
