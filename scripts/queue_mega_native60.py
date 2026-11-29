"""Wait for the live 2-user pilot, then run independent 20-user cohort."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
METHODS=('empty','direct','bm25','gpg','mem0','omem')
STAGES=[('pilot','mega_cost_pilot_2x60_v2.json','mega-cost-pilot-nex26-none-2x60-20261126',2),('preliminary','mega_method_preliminary_20x60_v1.json','mega-native60-nex26-none-preliminary-20u-v1',20)]


def valid(out,n):
    path=out/'results.jsonl'
    if not path.exists():return 0
    rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
    return len({(r['method'],r['id']) for r in rows if r['status']=='complete' and r['method'] in METHODS})


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-pilot',action='store_true');p.add_argument('--score-python',default=str(ROOT/'.mega-venv/Scripts/python.exe'));a=p.parse_args()
    if os.environ.get('PA_BENCH_ALT_MODEL')!='Nex-N2.6-W8A8':raise ValueError('Incorrect model protocol')
    pilot=ROOT/'results'/STAGES[0][2]
    if a.wait_pilot:
        print('WAITING_FOR_PILOT',flush=True)
        while not (pilot/'summary.json').exists():time.sleep(30)
    for stage,filename,dirname,n in STAGES:
        manifest=ROOT/'isolated_abcd'/filename; out=ROOT/'results'/dirname; out.mkdir(parents=True,exist_ok=True)
        print('BEGIN',stage,'users',n,'existing_valid',valid(out,n),flush=True)
        if valid(out,n)!=n*len(METHODS):
            with (out/'queue.log').open('a',encoding='utf8') as log,(out/'queue.err.log').open('a',encoding='utf8') as err:
                subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_mega_cost_pilot.py'),'--manifest',str(manifest),'--output',str(out),'--workers','10','--methods',*METHODS],cwd=ROOT,stdout=log,stderr=err,check=True)
        if valid(out,n)!=n*len(METHODS):raise RuntimeError(f'{stage} has {valid(out,n)}/{n*len(METHODS)} validated predictions; fix unresolved conditions before expanding')
        with (out/'scoring.log').open('a',encoding='utf8') as log:
            subprocess.run([a.score_python,'-B',str(ROOT/'scripts/score_mega_method_native60.py'),'--manifest',str(manifest),'--output',str(out),'--methods',*METHODS],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('END',stage,flush=True)
    print('MEGA_QUEUE_COMPLETE',flush=True)


if __name__=='__main__':main()
