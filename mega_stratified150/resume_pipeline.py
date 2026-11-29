"""Resume v2 initial pass, refresh result package, and execute staged recovery."""
import getpass
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def main():
    env=dict(os.environ,MEGA150_RUN_ID='mega150-qwen-v2',MEGA150_IDLE_SECONDS='60')
    env['MEGA150_KEY']=getpass.getpass('Nex credential (hidden): ')
    env['MEGA150_QWEN_KEY']=getpass.getpass('Qwen credential (hidden): ')
    safe={k:v for k,v in env.items() if k not in ('MEGA150_KEY','MEGA150_QWEN_KEY')}
    cmd=[sys.executable,'-X','utf8','-B','-u']
    watcher=subprocess.Popen(cmd+[str(HERE/'package_results.py'),'--watch'],env=safe,cwd=HERE)
    try:
        subprocess.run(cmd+[str(HERE/'run.py'),'--run'],env=env,cwd=HERE,check=True)
        watcher.wait(timeout=120)
        subprocess.run(cmd+[str(HERE/'recover_dns.py')],env=dict(env,MEGA150_IDLE_SECONDS='300'),cwd=HERE,check=True)
    finally:
        if watcher.poll() is None:
            watcher.terminate()
            watcher.wait()
if __name__=='__main__':main()
