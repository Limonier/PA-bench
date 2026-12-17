"""Local guardian: monitor worker process and genuine streamed-token activity."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import threading
import time

OUT=Path(__file__).resolve().parent/'results/mega150-qwen-v2/raw'
WAIT_TIMEOUT=0x102
SYNCHRONIZE=0x00100000

def read(name):
    try:return json.loads((OUT/name).read_text(encoding='utf8'))
    except (OSError,ValueError):return {}

def save(name,data):
    path=OUT/name
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(path)

def notice(message):
    # Local Windows desktop alert, independent of the Codex session.
    ctypes.windll.user32.MessageBoxW(None,message,'PA-bench 实验守护',
                                    0x30|0x10000|0x40000)

def event(kind,message,launch,blocking=False):
    row=dict(timestamp=time.time(),launch_id=launch,kind=kind,message=message)
    with (OUT/'watchdog_events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(message,flush=True)
    if blocking:notice(message)
    else:threading.Thread(target=notice,args=(message,),daemon=True).start()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--launch',required=True)
    parser.add_argument('--started',type=float,required=True)
    a=parser.parse_args()
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(SYNCHRONIZE,False,a.pid)
    last_token=a.started; alerted=False
    try:
        while True:
            now=time.time()
            status=read('dns_recovery_status.json')
            lifecycle=read('background_worker_status.json')
            heartbeat=read('token_heartbeat.json')
            last_token=max(last_token,float(heartbeat.get('timestamp',0)))
            alive=bool(handle and kernel.WaitForSingleObject(handle,0)==WAIT_TIMEOUT)
            silence=max(0,now-last_token)
            state=dict(launch_id=a.launch,worker_pid=a.pid,checked=now,last_token=last_token,
                       silence_seconds=round(silence,1),worker_alive=alive,stage=status.get('stage'),
                       priority=status.get('priority'),round=status.get('round'),alerted=alerted)
            if not alive:
                expected=(lifecycle.get('launch_id')==a.launch and lifecycle.get('stage')=='complete') or (status.get('stage')=='complete' and status.get('updated',0)>=a.started)
                paused=status.get('stage')=='paused' and status.get('updated',0)>=a.started
                state['stage']='complete' if expected else 'paused' if paused else 'unexpected_exit'
                save('watchdog_status.json',state)
                if not expected and not paused:
                    event('unexpected_exit',f'PA-bench 实验后台进程 {a.pid} 意外退出。最后收到 Token 已过 {silence:.0f} 秒。已保存的结果仍可恢复，请检查后台日志。',a.launch,True)
                return
            if silence>=180 and not alerted:
                event('token_silence',f'PA-bench 实验连续 {silence:.0f} 秒未收到模型 Token。后台仍存活，当前阶段：{status.get("stage")}，补跑轮次：{status.get("round")}。',a.launch)
                alerted=True
            elif silence<180 and alerted:
                alerted=False
                with (OUT/'watchdog_events.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(timestamp=now,launch_id=a.launch,kind='token_resumed'),ensure_ascii=False)+'\n')
            state['alerted']=alerted
            save('watchdog_status.json',state)
            time.sleep(5)
    finally:
        if handle:kernel.CloseHandle(handle)

if __name__=='__main__':main()
