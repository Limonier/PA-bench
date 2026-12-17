"""Launch two one-shot interactive Windows scheduled tasks; no API key at rest."""
import getpass
import argparse
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import threading
import time
import uuid

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/mega150-qwen-v2/raw'

def register(name,args):
    exe=Path(sys.executable).with_name('pythonw.exe')
    env=dict(os.environ,PA_BENCH_TASK_NAME=name,PA_BENCH_TASK_EXE=str(exe),
             PA_BENCH_TASK_ARGS=subprocess.list2cmdline(['-X','utf8','-B',*args]),
             PA_BENCH_TASK_CWD=str(HERE))
    script="""
    $ErrorActionPreference='Stop'
    $action=New-ScheduledTaskAction -Execute $env:PA_BENCH_TASK_EXE -Argument $env:PA_BENCH_TASK_ARGS -WorkingDirectory $env:PA_BENCH_TASK_CWD
    $identity=[System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $principal=New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Days 7)
    Register-ScheduledTask -TaskName $env:PA_BENCH_TASK_NAME -Action $action -Principal $principal -Settings $settings -ErrorAction Stop | Out-Null
    Start-ScheduledTask -TaskName $env:PA_BENCH_TASK_NAME -ErrorAction Stop
    """
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],env=env,check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def unregister(name):
    env=dict(os.environ,PA_BENCH_TASK_NAME=name)
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',
                    'Stop-ScheduledTask -TaskName $env:PA_BENCH_TASK_NAME -ErrorAction SilentlyContinue; Unregister-ScheduledTask -TaskName $env:PA_BENCH_TASK_NAME -Confirm:$false -ErrorAction SilentlyContinue'],
                   env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('recovery','final'),default='recovery')
    args=parser.parse_args()
    keys=dict(MEGA150_KEY=getpass.getpass('Nex credential (hidden): '),
              MEGA150_QWEN_KEY=getpass.getpass('Qwen credential (hidden): '))
    launch=uuid.uuid4().hex
    worker='PA-bench-Mega150-worker-'+launch
    guard='PA-bench-Mega150-watchdog-'+launch
    pipe=r'\\.\pipe\PA-bench-mega150-'+launch
    auth=secrets.token_bytes(32)
    results=queue.Queue()
    listener=Listener(pipe,family='AF_PIPE',authkey=auth)
    def exchange():
        try:
            with listener.accept() as conn:
                pid=int(conn.recv_bytes().decode())
                conn.send_bytes(json.dumps(keys).encode())
                results.put(pid)
        except BaseException as exc:results.put(exc)
    threading.Thread(target=exchange,daemon=True).start()
    started=time.time()
    try:
        register(worker,[str(HERE/'scheduled_worker.py'),'--pipe',pipe,'--auth',auth.hex(),'--launch',launch,'--mode',args.mode])
        pid=results.get(timeout=60)
        if isinstance(pid,BaseException):raise pid
        keys.clear()
        register(guard,[str(HERE/'scheduled_guard.py'),'--pid',str(pid),'--launch',launch,'--started',str(started)])
    except BaseException:
        unregister(worker);unregister(guard)
        raise
    finally:
        listener.close()
    info=dict(launch_id=launch,started=started,worker_pid=pid,worker_task=worker,watchdog_task=guard,detached=True,launcher='Windows Task Scheduler',mode=args.mode)
    path=OUT/'background_launch.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(path)
    print(json.dumps(info,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
