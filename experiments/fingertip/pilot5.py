"""Same five tracks: O-Mem then Mem0, five track workers, five API requests max."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(os.environ.get('FINGERTIP_PILOT5_OUTPUT',str(ROOT/'results/fingertip-memory-pilot5-20261127')))
SUBSET=ROOT/'data/fingertip_memory_pilot5_20261127.json'


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    measurements=[]
    for method in ('omem','mem0'):
        out=BASE/method
        args=[sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'run.py'),
            '--method',method,'--subset',str(SUBSET),'--limit','5','--api-concurrency','5',
            '--track-workers','5','--output',str(out)]
        if out.exists():args+=['--resume']
        begin=time.time()
        (BASE/'status.json').write_text(json.dumps({'status':'running','method':method,'started':begin}),encoding='utf8')
        with (BASE/(method+'.log')).open('a',encoding='utf8') as log:
            subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        latest={}
        for line in (out/'predictions.jsonl').read_text(encoding='utf8').splitlines():
            row=json.loads(line);latest[row['id']]=row
        assert len(latest)==5
        for row in latest.values():
            item={k:row.get(k) for k in ('id','status','preparation_wall_seconds','track_wall_seconds',
                'memory_tokens_reference','memory_artifact_chars','additional_prompt_tokens_reference',
                'raw20_prompt_tokens_reference','input_tokens_nex','failure_stage')}
            item.update(method=method,preparation_api_calls=sum(c.get('stage')!='answer' for c in row['calls']))
            answer=[c for c in row['calls'] if c.get('stage')=='answer']
            item['api_reported_answer_prompt_tokens']=(answer[-1].get('usage') or {}).get('prompt_tokens') if answer else None
            measurements.append(item)
        (BASE/'measurements.json').write_text(json.dumps(measurements,ensure_ascii=False,indent=2),encoding='utf8')
        with (BASE/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(measurements[0]));writer.writeheader();writer.writerows(measurements)
        print('METHOD_COMPLETE',method,'valid',sum(r['status']=='complete' for r in latest.values()),'/5',flush=True)
        # Score after answering; judge requests also remain within five workers.
        score_args=[sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'run.py'),
            '--score','--subset',str(SUBSET),'--output',str(out),'--api-concurrency','5']
        with (BASE/(method+'-scoring.log')).open('a',encoding='utf8') as log:
            subprocess.run(score_args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    (BASE/'status.json').write_text(json.dumps({'status':'complete','methods':['omem','mem0'],'tracks':10}),encoding='utf8')
    print('PILOT5_MEASUREMENTS_COMPLETE',flush=True)


if __name__=='__main__':main()
