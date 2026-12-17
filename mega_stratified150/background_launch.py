"""Start detached Windows worker and watchdog; credentials only in worker env."""
import ctypes
from ctypes import wintypes
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/mega150-qwen-v2/raw'
DETACHED=0x00000008|0x00000200|0x01000000

def launch(command,env,log):
    with log.open('a',encoding='utf8') as f:
        p=subprocess.Popen(command,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                           stdout=f,stderr=subprocess.STDOUT,close_fds=True,creationflags=DETACHED)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.IsProcessInJob.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)]
    kernel.IsProcessInJob.restype=wintypes.BOOL
    inside=wintypes.BOOL()
    if not kernel.IsProcessInJob(wintypes.HANDLE(int(p._handle)),None,ctypes.byref(inside)) or inside.value:
        p.terminate();p.wait()
        raise RuntimeError('Worker did not escape the launching job; refusing session-bound launch')
    return p

def main():
    key_nex=getpass.getpass('Nex credential (hidden): ')
    key_qwen=getpass.getpass('Qwen credential (hidden): ')
    launch_id=uuid.uuid4().hex
    started=time.time()
    safe=dict(os.environ,MEGA150_RUN_ID='mega150-qwen-v2',MEGA150_IDLE_SECONDS='300',
              MEGA150_LAUNCH_ID=launch_id,MEGA150_HEARTBEAT=str(OUT/'token_heartbeat.json'))
    safe.pop('MEGA150_KEY',None);safe.pop('MEGA150_QWEN_KEY',None)
    env=dict(safe,MEGA150_KEY=key_nex,MEGA150_QWEN_KEY=key_qwen)
    cmd=[sys.executable,'-X','utf8','-B','-u']
    worker=launch(cmd+[str(HERE/'background_worker.py')],env,OUT/'background-worker.log')
    try:
        guard=launch(cmd+[str(HERE/'watchdog.py'),'--pid',str(worker.pid),'--launch',launch_id,'--started',str(started)],
                     safe,OUT/'watchdog.log')
    except BaseException:
        worker.terminate();worker.wait()
        raise
    info=dict(launch_id=launch_id,started=started,worker_pid=worker.pid,watchdog_pid=guard.pid,detached=True)
    path=OUT/'background_launch.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(info,indent=2),encoding='utf8')
    temp.replace(path)
    print(json.dumps(info),flush=True)

if __name__=='__main__':main()
