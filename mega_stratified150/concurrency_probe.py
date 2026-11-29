"""Controlled 1/3/5/10 concurrent Qwen decode-throughput diagnostic."""
import getpass
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import probe_qwen as p

CAP=512
LEVELS=(1,3,5,10,1)

def trial(base,level,index,attempt):
    bar=threading.Barrier(level)
    def one(i):
        case=dict(base,probe_id=f'level-{level}-group-{index}-attempt-{attempt}-request-{i}')
        bar.wait()
        return p.probe(case,max_tokens=CAP)
    start=time.monotonic()
    with ThreadPoolExecutor(level) as pool:
        rows=list(pool.map(one,range(level)))
    seconds=time.monotonic()-start
    valid=[r for r in rows if r['status']=='complete' and r.get('usage') and r['usage'].get('completion_tokens')==CAP and r.get('last_token_seconds',0)>r.get('first_token_seconds',0)]
    rates=[r['usage']['completion_tokens']/(r['last_token_seconds']-r['first_token_seconds']) for r in valid]
    return dict(level=level,group=index,attempt=attempt,timestamp=datetime.now().isoformat(),elapsed_seconds=seconds,
                valid=len(valid),complete=sum(r['status']=='complete' for r in rows),errors=[r.get('error') for r in rows if r['status']!='complete'],
                median_decode_tokens_per_second=statistics.median(rates) if rates else None,
                min_decode_tokens_per_second=min(rates) if rates else None,max_decode_tokens_per_second=max(rates) if rates else None,
                median_first_token_seconds=statistics.median(r['first_token_seconds'] for r in valid) if valid else None,
                median_request_seconds=statistics.median(r['seconds'] for r in valid) if valid else None,
                aggregate_tokens_per_second=sum((r.get('usage') or {}).get('completion_tokens',0) for r in rows if r['status']=='complete')/seconds,
                requests=[{k:v for k,v in r.items() if k!='response'} for r in rows])

def main():
    p.OUT=p.HERE/'results/qwen-concurrency-probe'
    p.OUT.mkdir(exist_ok=True)
    base=next(c for c in p.cases() if c['method']=='mem0' and c['user']=='1448')
    os.environ['QWEN_PROBE_KEY']=getpass.getpass('Qwen credential (hidden): ')
    report=[]
    for index,level in enumerate(LEVELS):
        for attempt in (1,2):
            r=trial(base,level,index,attempt)
            report.append(r)
            (p.OUT/'summary.json').write_text(json.dumps(dict(cap=CAP,order=LEVELS,source_prompt_sha256=base['prompt_sha256'],groups=report),ensure_ascii=False,indent=2),encoding='utf8')
            print('concurrency',level,'attempt',attempt,'valid',r['valid'],'median rate',r['median_decode_tokens_per_second'],'aggregate',round(r['aggregate_tokens_per_second'],2),flush=True)
            if r['valid']==level:break
            time.sleep(10)
        time.sleep(8)

if __name__=='__main__':main()
