"""Task Scheduler entry point. Receive credentials once over an authenticated local pipe."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from multiprocessing.connection import Client

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/mega150-qwen-v2/raw'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pipe',required=True)
    p.add_argument('--auth',required=True)
    p.add_argument('--launch',required=True)
    p.add_argument('--mode',choices=('recovery','final'),default='recovery')
    a=p.parse_args()
    with (OUT/'background-worker.log').open('a',encoding='utf8',buffering=1) as log:
        sys.stdout=sys.stderr=log
        with Client(a.pipe,family='AF_PIPE',authkey=bytes.fromhex(a.auth)) as conn:
            conn.send_bytes(str(os.getpid()).encode())
            keys=json.loads(conn.recv_bytes().decode())
        os.environ.update(keys,MEGA150_RUN_ID='mega150-qwen-v2',MEGA150_IDLE_SECONDS='300',
                          MEGA150_LAUNCH_ID=a.launch,MEGA150_MODE=a.mode,MEGA150_HEARTBEAT=str(OUT/'token_heartbeat.json'))
        del keys
        sys.argv=[str(HERE/'background_worker.py')]
        runpy.run_path(str(HERE/'background_worker.py'),run_name='__main__')
