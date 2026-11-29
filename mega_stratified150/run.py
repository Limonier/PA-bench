"""Run frozen 150-item benchmark. No gold labels enter memory/answer generation."""
import argparse
import getpass
import hashlib
import json
import os
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import math
import re
import subprocess
import sys
import threading
import time

import numpy as np
from memory import mem0,omem,retrieve,record_text,dumps
from transport import ask,MODEL,QWEN,IDLE_SECONDS

HERE=Path(__file__).resolve().parent
RUN_ID=os.getenv('MEGA150_RUN_ID','mega150-v1')
OUT=HERE/'results' if RUN_ID=='mega150-v1' else HERE/'results'/RUN_ID/'raw'
CONSTRUCT_MODEL=QWEN if RUN_ID=='mega150-qwen-v2' else MODEL
METHODS=('empty','raw','bm25','mem0','omem')
LOCK=threading.Lock()
EMBED_LOCK=threading.Lock()

def save(path,v):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)

def log(row):
    with LOCK,(OUT/'calls.jsonl').open('a',encoding='utf8') as f:
        f.write(dumps(row)+'\n')

def call(prompt,effort,user,method,stage):
    start=time.monotonic()
    model=CONSTRUCT_MODEL if stage=='construct' else MODEL
    row=dict(user=user,method=method,stage=stage,model=model,effort=effort,idle_seconds=IDLE_SECONDS,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    try:
        result=ask(prompt,effort,model)
        row.update(status='complete',usage=result['usage'],reasoning_chars=result['reasoning_chars'],timing=result.get('timing'))
        return result['answer']
    except Exception as e:
        row.update(status='failed',error=type(e).__name__,detail=str(e)[:200],timing=getattr(e,'timing',None))
        raise
    finally:
        row['seconds']=time.monotonic()-start
        log(row)

class Encoder:
    def __init__(self):
        self.process=subprocess.Popen([str(HERE.parent/'.retrieval-venv/Scripts/python.exe'),'-X','utf8','-B','-u',str(HERE/'embed.py')],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',cwd=HERE)
        if self.process.stdout.readline().strip()!='ready':raise RuntimeError('local encoder did not initialize')
    def rank(self,entries,query,k):
        texts=[query]+[e['text'] for e in entries]
        with EMBED_LOCK:
            self.process.stdin.write(dumps(texts)+'\n');self.process.stdin.flush()
            v=np.asarray(json.loads(self.process.stdout.readline()))
        order=np.argsort(-(v[1:]@v[0]),kind='stable')[:k]
        return [entries[int(i)] for i in order]
    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)

def lexical(history,query,k=8,rare=False):
    tokens=lambda x:re.findall(r'\w+',x.lower())
    docs=[Counter(tokens(r['text']+' '+r['answer'])) for r in history]
    qs=set(tokens(query)); avg=sum(d.total() for d in docs)/len(docs)
    df={t:sum(t in d for d in docs) for t in qs}
    def score(i):
        d=docs[i]
        if rare:return sum(1/df[t] for t in qs if d[t] and df[t])
        return sum(math.log1p((len(docs)-df[t]+.5)/(df[t]+.5))*d[t]*2.2/(d[t]+1.2*(.25+.75*d.total()/avg)) for t in qs if d[t])
    return [history[i] for i in sorted(range(len(docs)),key=lambda i:(-score(i),i))[:k]]

def dns_failed(path):
    if not path.exists():return False
    row=json.loads(path.read_text(encoding='utf8'))
    return row.get('status')=='failed' and row.get('error')=='gaierror'

def retryable_failed(path):
    if not path.exists():return False
    row=json.loads(path.read_text(encoding='utf8'))
    if row.get('status')!='failed':return False
    if row.get('error')=='gaierror':return True
    return (row.get('error')=='TimeoutError' and row.get('stage','answer') in ('answer','construct')
            and row.get('idle_seconds',60)<300 and 'no token' in row.get('detail',''))

def answer(t,evidence,method,retry_dns=False):
    path=OUT/'predictions'/method/(t['id']+'.json')
    if path.exists() and not (retry_dns and retryable_failed(path)):return
    q=t['question']; options=q['options']
    query=q['text']+'\nOptions:\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(options))
    prompt='Predict the actual option this individual would choose, using their supplied previous questionnaire answers if useful. Output only the 1-based integer option number.\nPERSONAL HISTORY:\n'+evidence+'\nQUESTION:\n'+query
    row=dict(id=t['id'],user=t['user'],stratum=t['stratum'],method=method,idle_seconds=IDLE_SECONDS)
    if method in ('mem0','omem'):
        row['retrieved_evidence']=json.loads(evidence)
    try:
        result=call(prompt,'medium',t['user'],method,'answer')
        row['answer']=result
        if not re.fullmatch(r'\s*\d+\s*',result) or not 1<=int(result)<=len(options):raise ValueError('invalid option')
        row.update(status='complete',prediction=int(result)-1)
    except Exception as e:
        row.update(status='failed',error=type(e).__name__,detail=str(e)[:200])
    save(path,row)
    print(method,t['id'],row['status'],flush=True)

def job(method,user,targets,history,encoder,retry_dns=False):
    targets=[t for t in targets if not (p:=OUT/'predictions'/method/(t['id']+'.json')).exists() or (retry_dns and retryable_failed(p))]
    if not targets:return
    profile=None
    if method in ('mem0','omem'):
        path=OUT/'memory'/method/(user+'.json')
        try:
            if path.exists():profile=json.loads(path.read_text(encoding='utf8'))
            else:
                trace=OUT/'memory_traces'/method/(user+'.json')
                stages=json.loads(trace.read_text(encoding='utf8')) if trace.exists() else []
                cached={s['prompt_sha256']:s['response'] for s in stages}
                def construct(prompt):
                    key=hashlib.sha256(prompt.encode()).hexdigest()
                    if key in cached:return cached[key]
                    result=call(prompt,'none',user,method,'construct')
                    stages.append(dict(prompt_sha256=key,response=result))
                    save(trace,stages)
                    return result
                profile=(mem0 if method=='mem0' else omem)(history,construct)
                save(path,profile)
        except Exception as e:
            for t in targets:
                p=OUT/'predictions'/method/(t['id']+'.json')
                if not p.exists() or (retry_dns and retryable_failed(p)):save(p,dict(id=t['id'],user=user,stratum=t['stratum'],method=method,status='failed',stage='construct',idle_seconds=IDLE_SECONDS,error=type(e).__name__,detail=str(e)[:200]))
            print(method,user,'construct failed',type(e).__name__,flush=True)
            return
    for t in targets:
        try:
            q=t['question']; query=q['text']+'\n'+dumps(q['options'])
            if method=='empty':ev='[No personal history]'
            elif method=='raw':ev='\n'.join(map(record_text,history))
            elif method=='bm25':ev='\n'.join(map(record_text,lexical(history,query)))
            else:ev=retrieve(method,profile,history,query,encoder.rank,lambda h,q,k:lexical(h,q,k,rare=True))
            answer(t,ev,method,retry_dns=retry_dns)
        except Exception as e:
            save(OUT/'predictions'/method/(t['id']+'.json'),dict(id=t['id'],user=user,stratum=t['stratum'],method=method,status='failed',stage='retrieve',idle_seconds=IDLE_SECONDS,error=type(e).__name__,detail=str(e)[:200]))

def score(targets):
    report={}
    for method in METHODS:
        report[method]={}
        for group in ('repeat','transfer','novel'):
            subset=[t for t in targets if t['stratum']==group]
            complete=correct=attempted=0
            for t in subset:
                p=OUT/'predictions'/method/(t['id']+'.json')
                if p.exists():
                    attempted+=1
                    r=json.loads(p.read_text(encoding='utf8'))
                    if r['status']=='complete':
                        complete+=1;correct+=r['prediction']==t['gold']
            report[method][group]=dict(expected=len(subset),attempted=attempted,valid=complete,correct=correct,accuracy_all=correct/len(subset),accuracy_valid=correct/complete if complete else None)
    save(OUT/'summary.json',report)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    targets=data['targets']
    OUT.mkdir(parents=True,exist_ok=True)
    if not (args.run or args.probe):
        score(targets);return
    if not os.environ.get('MEGA150_KEY'):
        assert sys.stdin.isatty()
        os.environ['MEGA150_KEY']=getpass.getpass('Nex credential (hidden): ')
    if CONSTRUCT_MODEL==QWEN and not os.environ.get('MEGA150_QWEN_KEY'):
        os.environ['MEGA150_QWEN_KEY']=getpass.getpass('Qwen credential (hidden): ')
    config=dict(run_id=RUN_ID,construct_model=CONSTRUCT_MODEL,construct_effort='none',
         answer_model=MODEL,answer_effort='medium',workers=10,idle_seconds=60,token_cap=None,
         dataset_sha256=hashlib.sha256((HERE/'dataset.json').read_bytes()).hexdigest())
    cfg_path=OUT/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding='utf8'))!=config:
        raise RuntimeError('existing run configuration differs')
    resume=cfg_path.exists() and all((OUT/f'probe-{effort}.json').exists() for effort in ('none','medium')) and not args.probe
    if not resume:
        # Verify endpoint modes for new runs. A resumed identical run already
        # has verified probes; avoid discarding its checkpoint for a DNS error.
        for effort in ('none','medium'):
            prompt='Return only the digit 7.' if effort=='none' else 'Compute 37 * 19 - 696. Return only the integer.'
            result=ask(prompt,effort,CONSTRUCT_MODEL if effort=='none' else MODEL)
            save(OUT/f'probe-{effort}.json',result)
            if not re.fullmatch(r'\s*7\.?\s*',result['answer']):raise RuntimeError('mode probe failed')
            if effort=='medium' and not (result['reasoning_chars'] or ((result['usage'] or {}).get('completion_tokens_details') or {}).get('reasoning_tokens',0)):
                raise RuntimeError('medium probe returned no evidence of enabled reasoning')
    if args.probe:return
    save(cfg_path,config)
    if RUN_ID=='mega150-qwen-v2':
        # Same exact prediction prompts/model: reuse valid baseline results.
        for m in ('empty','raw','bm25'):
            for p in (HERE/'results'/'predictions'/m).glob('*.json'):
                destination=OUT/'predictions'/m/p.name
                r=json.loads(p.read_text(encoding='utf8'))
                if r['status']=='complete' and not destination.exists():
                    save(destination,dict(r,reused=True,source=str(p.relative_to(HERE))))
        score(targets)
    by=defaultdict(list)
    for t in targets:by[t['user']].append({k:v for k,v in t.items() if k not in ('gold','evidence_ids')})
    encoder=Encoder()
    try:
        # 10 workers across all calls; each user-method job is serial.
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures=[pool.submit(job,m,u,ts,data['histories'][u],encoder) for u,ts in by.items() for m in METHODS]
            for f in as_completed(futures):
                f.result();score(targets)
    finally:
        encoder.close()

if __name__=='__main__':main()
