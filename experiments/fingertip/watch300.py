"""Attach to the existing queue; resume only after both owner and worker exit."""
import ctypes
from ctypes import wintypes
import json
import msvcrt
import subprocess
import sys
import time
from pilot300 import OUT, ROOT, PYTHON, write

def alive(pid):
    if not pid:return False
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    api.OpenProcess.restype=wintypes.HANDLE
    api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    api.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=api.OpenProcess(0x1000,False,int(pid))
    if not handle:
        if ctypes.get_last_error()==87:return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        code=wintypes.DWORD()
        if not api.GetExitCodeProcess(handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
        return code.value==259
    finally:api.CloseHandle(handle)

def action(owner,worker,status):
    if owner:return 'monitoring'
    if worker:return 'recover_orphan'
    if status in ('complete','complete_with_failures'):return 'finished'
    return 'restart'

def run():
    with (OUT/'watchdog.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        attempts=0
        while True:
            try:
                launcher=json.loads((OUT/'launcher.json').read_text(encoding='utf8'))
                status=json.loads((OUT/'status.json').read_text(encoding='utf8'))
                owner=alive(launcher.get('pid'))
                worker=alive(status.get('pid')) if status.get('status') in ('generating','scoring') else False
                state=action(owner,worker,status.get('status'))
                write(OUT/'watchdog-status.json',dict(state=state,updated=time.time(),owner_alive=owner,worker_alive=worker,restarts=attempts,experiment_status=status.get('status'),valid=status.get('valid')))
                if state=='finished':return
                if state=='recover_orphan':
                    with (OUT/'watchdog-events.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps(dict(event='recover_orphan',time=time.time(),worker_pid=status['pid']))+'\n')
                    subprocess.run(['taskkill','/PID',str(int(status['pid'])),'/T','/F'],check=True,stdout=subprocess.DEVNULL)
                    continue
                if state=='restart':
                    attempts+=1
                    delay=min(120,15*2**min(attempts-1,3))
                    with (OUT/'watchdog-events.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps(dict(event='restart_scheduled',time=time.time(),restart=attempts,delay_seconds=delay,previous_status=status.get('status')))+'\n')
                    time.sleep(delay)
                    # Recheck immediately before launch; never create a duplicate writer.
                    current=json.loads((OUT/'launcher.json').read_text(encoding='utf8'))
                    if alive(current.get('pid')):continue
                    with (OUT/'watchdog-runner.log').open('a',encoding='utf8') as log:
                        process=subprocess.Popen([str(PYTHON),'-X','utf8','-B','-u',str(ROOT/'experiments/fingertip/pilot300.py'),'--run','--resume'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                    time.sleep(10)
                else:time.sleep(15)
            except (OSError,ValueError,subprocess.CalledProcessError) as exc:
                with (OUT/'watchdog-events.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(event='monitor_error',time=time.time(),error=type(exc).__name__))+'\n')
                time.sleep(15)

if __name__=='__main__':
    if '--self-check' in sys.argv:
        assert action(True,False,'needs_attention')=='monitoring'
        assert action(False,True,'generating')=='recover_orphan'
        assert action(False,False,'needs_attention')=='restart'
        assert action(False,False,'complete')=='finished'
        assert action(False,False,'complete_with_failures')=='finished'
        print('Watchdog checks passed; no experiment touched.')
    else:run()
