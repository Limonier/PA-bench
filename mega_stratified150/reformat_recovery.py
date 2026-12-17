"""Supplemental answer-only recovery for persistent exact-prompt stalls."""
import getpass
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

os.environ.setdefault('MEGA150_RUN_ID','mega150-qwen-v2')
os.environ.setdefault('MEGA150_IDLE_SECONDS','300')
from run import HERE, OUT, MODEL, lexical, parse_option, save
from memory import dumps,record_text
from transport import ask

DEST=OUT.parent/'reformat_recovery'

def task(t,m,old,history):
    q=t['question']; options=q['options']
    query=q['text']+'\nOptions:\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(options))
    if m=='bm25':
        ev='\n'.join(record_text(r) for r in lexical(history,q['text']+'\n'+dumps(options)))
    else:
        ev=dumps(old['retrieved_evidence'])
    instruction='Predict the actual option this individual would choose, using their supplied previous questionnaire answers if useful. Output only the 1-based integer option number.'
    original=instruction+'\nPERSONAL HISTORY:\n'+ev+'\nQUESTION:\n'+query
    prompt=instruction+'\n\nQUESTION:\n'+query+'\n\nPERSONAL HISTORY:\n'+ev
    row=dict(id=t['id'],user=t['user'],method=m,stratum=t['stratum'],model=MODEL,effort='medium',
             variant='question_before_history',original_prompt_sha256=hashlib.sha256(original.encode()).hexdigest(),
             prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),status='running')
    try:
        result=ask(prompt,'medium',MODEL)
        row.update(answer=result['answer'],usage=result.get('usage'),timing=result.get('timing'))
        row.update(status='complete',prediction=parse_option(row['answer'],options))
    except Exception as e:
        row.update(status='failed',error=type(e).__name__,detail=str(e)[:200],timing=getattr(e,'timing',None))
    save(DEST/m/(t['id']+'.json'),row)
    print(m,t['id'],row['status'],flush=True)
    return row

def main():
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    targets=[]
    for m in ('mem0','omem','bm25'):
        for t in data['targets']:
            if m=='bm25' and t['id']!='novel-114':continue
            path=OUT/'predictions'/m/(t['id']+'.json')
            old=json.loads(path.read_text(encoding='utf8'))
            if old.get('status')=='failed' and old.get('stage','answer')=='answer':
                if m=='bm25' or 'retrieved_evidence' in old:targets.append((t,m,old))
    if not targets:return
    os.environ['MEGA150_KEY']=getpass.getpass('Nex credential (hidden): ')
    with ThreadPoolExecutor(max_workers=min(7,len(targets))) as pool:
        futures=[pool.submit(task,t,m,old,data['histories'][t['user']]) for t,m,old in targets]
        rows=[f.result() for f in as_completed(futures)]
    save(DEST/'summary.json',rows)

if __name__=='__main__':main()
