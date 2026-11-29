"""Wait for raw300 generation, Qwen scoring and cooldown before the formal pilot."""
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASELINE=ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127'
OUT=ROOT/'results/fingertip-memory-pilot5-after-baseline-20261127'
OLD=ROOT/'results/fingertip-memory-pilot5-20261127'


def baseline_ready():
    try:
        status=json.loads((BASELINE/'status.json').read_text(encoding='utf8'))
        scores=json.loads((BASELINE/'scores.json').read_text(encoding='utf8'))
        return status['status']=='complete' and scores['valid_predictions']==300 and scores['SR1_judged']==300
    except (OSError,ValueError,KeyError):
        return False


def process_active(pid):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=wintypes.HANDLE
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        return ctypes.get_last_error()==5  # Access denied: do not assume idle.
    try:
        code=wintypes.DWORD()
        return not kernel.GetExitCodeProcess(wintypes.HANDLE(handle),ctypes.byref(code)) or code.value==259
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stop=json.loads((OLD/'interruption.json').read_text(encoding='utf-8-sig'))
    stopped=datetime.fromisoformat(stop['time'].replace('Z','+00:00')).timestamp()
    earliest=stopped+1800
    while True:
        ready=baseline_ready()
        launch=json.loads((BASELINE/'launcher.json').read_text(encoding='utf-8-sig'))
        idle=not process_active(launch['pid'])
        cooling=time.time()<earliest
        (OUT/'status.json').write_text(json.dumps({'status':'waiting_for_baseline',
            'baseline_generation_and_scoring_complete':ready,'baseline_process_exited':idle,
            'cooldown_remaining_seconds':max(0,round(earliest-time.time())),
            'methods':['omem','mem0'],'track_workers':5,'max_api_concurrency':5,
            'excluded_overlap_trial':str(OLD.relative_to(ROOT))}),encoding='utf8')
        if ready and idle and not cooling:break
        time.sleep(30)
    print('BASELINE_FINISHED_AND_COOLDOWN_PASSED',flush=True)
    env=dict(os.environ,FINGERTIP_PILOT5_OUTPUT=str(OUT))
    subprocess.run([sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'pilot5.py')],
        cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
