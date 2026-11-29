"""Hold the authorized Qwen credential in memory; score each finished method in order."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/fingertip-memory-pilot5-after-baseline-20261127'


def main():
    assert os.environ.get('PA_BENCH_ALT_MODEL')=='Qwen3.8-27B'
    for method in ('omem','mem0'):
        out=BASE/method
        while True:
            latest={}
            try:
                for line in (out/'predictions.jsonl').read_text(encoding='utf8').splitlines():
                    r=json.loads(line);latest[r['id']]=r
            except (OSError,ValueError):pass
            if len(latest)==5:break
            time.sleep(15)
        with (BASE/(method+'-authorized-judge.log')).open('a',encoding='utf8') as log:
            subprocess.run([sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'run.py'),
                '--score','--subset',str(ROOT/'data/fingertip_memory_pilot5_20261127.json'),
                '--output',str(out),'--api-concurrency','5'],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,check=True)
        print('AUTHORIZED_QWEN_SCORE_COMPLETE',method,flush=True)


if __name__=='__main__':main()
