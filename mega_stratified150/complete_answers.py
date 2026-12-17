"""Recover persistent answer stalls using fixed presentation variants, without using gold answers."""
import getpass
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor,as_completed

os.environ.setdefault('MEGA150_RUN_ID','mega150-qwen-v2')
os.environ.setdefault('MEGA150_IDLE_SECONDS','300')
from run import HERE,OUT,MODEL,lexical,parse_option,save
from memory import dumps,record_text
from transport import ask

DEST=OUT.parent/'completion_recovery'
VARIANTS=('structured_messages','structured_json','delimited_text')
LABELS={'empty':'Empty','raw':'Full history','bm25':'BM25','mem0':'Mem0','omem':'O-Mem'}

def evidence(t,m,old,history):
    if m=='bm25':
        q=t['question']; query=q['text']+'\n'+dumps(q['options'])
        return lexical(history,query)
    if m=='raw':return history
    if m=='empty':return []
    return old['retrieved_evidence']

def task(t,m,old,h,v):
    q=t['question']; options=q['options']
    ev=evidence(t,m,old,h)
    instruction='Simulate the participant whose previous survey choices are supplied. Predict which of the listed options this individual would actually choose. Return just the 1-based option number.'
    query=q['text']+'\nOptions:\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(options))
    if v=='structured_messages':
        messages=[dict(role='system',content=instruction),dict(role='user',content='Question:\n'+query+'\n\nPrior survey evidence:\n'+json.dumps(ev,ensure_ascii=False,indent=2))]
    elif v=='structured_json':
        messages=[dict(role='user',content=instruction+'\n'+json.dumps(dict(question=q['text'],options=[dict(number=i+1,label=x) for i,x in enumerate(options)],prior_evidence=ev),ensure_ascii=False,indent=2))]
    else:
        messages=[dict(role='user',content='BEGIN PRIOR SURVEY EVIDENCE\n'+json.dumps(ev,ensure_ascii=False,indent=2)+'\nEND PRIOR SURVEY EVIDENCE\n\n'+query+'\n\n'+instruction)]
    row=dict(id=t['id'],user=t['user'],method=m,stratum=t['stratum'],model=MODEL,effort='medium',
             variant=v,message_sha256=hashlib.sha256(dumps(messages).encode()).hexdigest(),status='running',started=time.time())
    try:
        value=ask(None,'medium',MODEL,messages=messages)
        row.update(answer=value['answer'],usage=value.get('usage'),timing=value.get('timing'))
        row.update(status='complete',prediction=parse_option(row['answer'],options))
    except Exception as e:
        row.update(status='failed',error=type(e).__name__,detail=str(e)[:200],timing=getattr(e,'timing',None))
    row['seconds']=time.time()-row['started']
    save(DEST/'attempts'/v/m/(t['id']+'.json'),row)
    print(v,m,t['id'],row['status'],flush=True)
    return row

def main():
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    targets=[]
    chosen={}
    old_results=OUT.parent/'reformat_recovery'/'summary.json'
    if old_results.exists():
        for row in json.loads(old_results.read_text(encoding='utf8')):
            if row['status']=='complete':chosen[row['method'],row['id']]=row
    for m in LABELS:
        for t in data['targets']:
            p=OUT/'predictions'/m/(t['id']+'.json')
            old=json.loads(p.read_text(encoding='utf8'))
            if old['status']=='failed':
                targets.append((t,m,old))
    chosen={k:v for k,v in chosen.items() if any((m,t['id'])==k for t,m,_ in targets)}
    os.environ['MEGA150_KEY']=getpass.getpass('Nex credential (hidden): ')
    for variant in VARIANTS:
        pending=[(t,m,old) for t,m,old in targets if (m,t['id']) not in chosen]
        if not pending:break
        print(f'Variant {variant}: {len(pending)} remaining',flush=True)
        with ThreadPoolExecutor(max_workers=min(10,len(pending))) as pool:
            futures=[pool.submit(task,t,m,old,data['histories'][t['user']],variant) for t,m,old in pending]
            for f in as_completed(futures):
                row=f.result()
                if row['status']=='complete':chosen[row['method'],row['id']]=row
        save(DEST/'selected.json',list(chosen.values()))
    pending=[dict(method=m,id=t['id']) for t,m,_ in targets if (m,t['id']) not in chosen]
    save(DEST/'summary.json',dict(recovered=list(chosen.values()),remaining=pending))
    print('Recovery completed:',len(chosen),'restored,',len(pending),'remaining',flush=True)

if __name__=='__main__':main()
