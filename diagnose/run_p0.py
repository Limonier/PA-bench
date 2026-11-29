"""Independent P0 runner. Gold is only used by the scoring process."""
import argparse, hashlib, json, math, os, re, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'digital_twin_methods/.deps')]
for k,v in {'USE_TORCH':'1','USE_TF':'0','USE_FLAX':'0','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}.items():
    os.environ.setdefault(k,v)
from run_memory_pairing import cases, prompt_for, TaskModel, History, backend_for, encoder, nex_tokenizer
from timed_nex import request_model, load_key, phase
import nex_vita_transport
from fingertip import rows as finger_rows
from digital_twin_methods.bench_inputs import fingertip_history

FINGER=ROOT/'data/fingertip_raw_300_nex26_random_20261127.json'
MEGA=ROOT/'isolated_abcd/mega_three_baselines_combined_100x60_20261127.json'
OLD_F=ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127'
OLD_M=ROOT/'results/mega-three-baselines-nex26-none-20261127/combined-100u-after-completion'
ARMS=('E','R','S','B','H_auto','M')
BUDGET=2048
LOCK=Lock()
REQUEST_DEADLINE_SECONDS=180

# Bound stalled network requests independently of the unchanged token budget.
def bounded_phase(prompt,effort,seconds,**options):
    return phase(prompt,effort,REQUEST_DEADLINE_SECONDS if seconds is None else seconds,**options)

nex_vita_transport.phase=bounded_phase

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s] if p.exists() else []
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(p)
def append(p,obj):
    with LOCK,p.open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush()
def use_model(name):
    current=os.getenv('PA_BENCH_ALT_MODEL')
    if name=='Nex-N2.6-W8A8':
        if current!=name or not os.getenv('PA_BENCH_ALT_KEY'):
            raise RuntimeError('Nex 2.6 requires its authorized model credential; use secure_start.py')
    elif current!=name or not os.getenv('PA_BENCH_ALT_KEY'):
        os.environ['PA_BENCH_ALT_KEY']=load_key()
    os.environ['PA_BENCH_ALT_MODEL']=name
    assert request_model('none')==name
def terms(s):
    out=[]
    for c in re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',s.lower()):
        out.extend([c] if c.isascii() else list(c)+[c[i:i+2] for i in range(len(c)-1)])
    return out
def bm25(h,q):
    docs=[Counter(terms(x.text)) for x in h]; query=set(terms(q))
    avg=sum(d.total() for d in docs)/len(docs) or 1
    df={t:sum(t in d for d in docs) for t in query}
    def score(i):
        d=docs[i]
        return sum(math.log1p((len(docs)-df[t]+.5)/(df[t]+.5))*d[t]*2.2/(d[t]+1.2*(.25+.75*d.total()/avg)) for t in query if d[t])
    return sorted(range(len(h)),key=lambda i:(-score(i),-i))[:8]
def length(s):return len(nex_tokenizer().encode(s,add_special_tokens=False).ids)
def format_evidence(b,texts):return str(texts) if b=='fingertip' else '\n'.join(texts)
def pack(b,h,idx):
    picked=[]
    for i in idx:
        if length(format_evidence(b,[h[j].text for j in picked+[i]]))>BUDGET:break
        picked.append(i)
    return picked
def mh(u):
    return [History(f'{k.split("|",1)[-1]}\nAnswer: {v}',query=k.split('|',1)[-1],chosen=v) for k,v in dict(u['history']).items()]
def affinity(hs):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(tokenizer=terms,token_pattern=None,max_features=16000,sublinear_tf=True).fit_transform(['\n'.join(x.text for x in h) for h in hs])
def mega_cases(ids):
    users=read(MEGA)['users']; hs=[mh(u) for u in users]
    x=affinity(hs); sim=(x@x.T).toarray()
    out=[]
    for i,u in enumerate(users):
        if u['id'] not in ids:continue
        j=max((k for k in range(len(users)) if k!=i),key=lambda k:(sim[i,k],users[k]['id']))
        out.append(dict(id=u['id'],user_id=str(u['user_id']),history=hs[i],history_ids=list(dict(u['history'])),
                        donor=users[j]['id'],donor_history=hs[j],donor_ids=list(dict(users[j]['history'])),
                        similarity=float(sim[i,j]),query=u['survey_text'],survey=u['survey_text'],template=u['prompt_template']))
    return sorted(out,key=lambda c:c['id'])
def finger_cases(ids):
    work=[c for c in cases('fingertip',FINGER) if c['id'] in ids]; by=defaultdict(list)
    for r in finger_rows('total.csv'):by[str(r['user_id'])].append(r)
    out=[]
    for c in work:
        donors=[]
        for u,rs in sorted(by.items()):
            if u==str(c['user_id']):continue
            h=fingertip_history(rs,u,c['time'],20)
            if len(h)==20 and all(v.timestamp<c['time'] for v in h):donors.append((u,h))
        if not donors:raise ValueError('No valid donor '+c['id'])
        x=affinity([c['history']]+[h for _,h in donors]); sim=(x[0]@x[1:].T).toarray()[0]
        i=max(range(len(donors)),key=lambda k:(sim[k],donors[k][0])); u,h=donors[i]
        out.append(dict(c,donor=u,donor_history=h,similarity=float(sim[i]),donor_ids=[f'{u}/{v.timestamp}' for v in h]))
    return sorted(out,key=lambda c:c['id'])
def evidence_prompt(c):
    return ("Select up to eight prior records that help predict this person's actual choice or next intent. "
            "Use ONLY the current situation and the records, favor concrete analogous decisions and contextual fit. "
            "Output only a JSON array of unique 1-based record numbers; [] if none.\nCURRENT:\n"+c['query']+
            "\nHISTORY:\n"+'\n'.join(f'{i+1}. {h.text}' for i,h in enumerate(c['history'])))
def selection(raw,n):
    s=raw.strip()
    if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
    v=json.loads(s)
    if not isinstance(v,list) or len(v)>8 or len(set(v))!=len(v) or any(type(i) is not int or not 1<=i<=n for i in v):
        raise ValueError('Invalid selection')
    return [i-1 for i in v]
def make_prompt(b,c,texts):
    if b=='fingertip':
        return prompt_for(b,dict(c,history=[History(t) for t in texts]),'raw',concise_reasoning=True)[0]
    ev=format_evidence(b,texts) or '[Empty Persona Profile]'
    assert c['template'].count('__FROZEN_PERSONA__')==1
    return c['template'].replace('__FROZEN_PERSONA__',ev,1)
def clipped(b,s):
    if not s.strip():return [],False
    ids=nex_tokenizer().encode(s,add_special_tokens=False).ids
    if length(format_evidence(b,[s]))<=BUDGET:return [s],False
    while ids:
        ids=ids[:min(len(ids)-32,BUDGET-16)]
        text=nex_tokenizer().decode(ids,skip_special_tokens=True)
        if length(format_evidence(b,[text]))<=BUDGET:return [text],True
    return [],True
def trial(b,c,a,out,attempt):
    model=TaskModel(answer_limit=None,answer_effort='none')
    item=dict(id=c['id'],user_id=str(c['user_id']),method=a,attempt=attempt,status='running',model=request_model('none'),effort='none')
    h=c['history']; memory=None;t=time.monotonic()
    try:
        chosen=[];texts=[]
        if a=='R':chosen=list(range(len(h)))
        elif a=='S':
            h=c['donor_history'];chosen=list(range(len(h)));item.update(donor=c['donor'],similarity=c['similarity'])
        elif a=='B':chosen=pack(b,h,bm25(h,c['query']))
        elif a=='H_auto':
            model.stage='memory_read'
            raw=model([{'role':'user','content':evidence_prompt(c)}],temperature=0)
            item['selector_response']=raw;chosen=pack(b,h,selection(raw,len(h)))
        elif a=='M':
            model.stage='memory_write'
            memory=backend_for('pgmem',b,model,out/'local_memory'/b/c['id'].replace(':','_')/str(attempt))
            memory.update(h);model.stage='memory_read'
            if b=='fingertip' and hasattr(memory,'set_prediction_time'):memory.set_prediction_time(c['time'])
            s=memory.retrieve(c['query']) or ''
            item['retrieved_memory_unpacked']=s
            texts,item['memory_truncated']=clipped(b,s)
        if a!='M':texts=[h[i].text for i in chosen]
        keys=c['donor_ids'] if a=='S' else c['history_ids']
        item.update(evidence_ids=[keys[i] for i in chosen],evidence=texts,evidence_tokens=length(format_evidence(b,texts)),memory_empty=not texts)
        prompt=make_prompt(b,c,texts);item['prompt_sha256']=hashlib.sha256(prompt.encode()).hexdigest()
        model.stage='answer';raw=model([{'role':'user','content':prompt}],temperature=0).strip();item['answer']=raw
        if b=='mega':
            model.stage='validation'
            proc=subprocess.run([str(ROOT/'.mega-venv/Scripts/python.exe'),'-E','-X','utf8','-B','-c',
                'import json,sys;from mega import parse_prediction;x=json.load(sys.stdin);print(json.dumps(parse_prediction(x["answer"],x["survey"],{}),ensure_ascii=True))'],
                cwd=ROOT/'scripts',input=json.dumps({'answer':raw,'survey':c['survey']},ensure_ascii=True),
                text=True,capture_output=True,check=True)
            item['prediction']=json.loads(proc.stdout)
        else:item['prediction']=raw
        item['status']='complete'
    except Exception as e:
        item.update(status='failed',failure_stage=model.stage,error_type=type(e).__name__,error=str(e)[:250])
    finally:
        if memory is not None and hasattr(memory,'close'):
            try:memory.close()
            except Exception as e:item['close_error']=type(e).__name__
    item.update(calls=model.calls,seconds=time.monotonic()-t)
    return item
def reuse(b,c,a):
    if b=='fingertip' and a=='R':
        old=next((r for r in reversed(lines(OLD_F/'predictions.jsonl')) if r['id']==c['id'] and r['status']=='complete'),None)
        if old and old.get('prompt')==make_prompt(b,c,[h.text for h in c['history']]):
            return dict(old,method=a,reused=True,source=str(OLD_F.relative_to(ROOT)))
    if b=='mega' and a in ('E','R'):
        m={'E':'empty','R':'direct'}[a]
        old=next((r for r in reversed(lines(OLD_M/'results.jsonl')) if r['id']==c['id'] and r['method']==m and r['status']=='complete'),None)
        p=make_prompt(b,c,[] if a=='E' else [h.text for h in c['history']])
        if old and old.get('answer_prompt_sha256')==hashlib.sha256(p.encode()).hexdigest():
            return dict(old,method=a,reused=True,source=str(OLD_M.relative_to(ROOT)))
    return None
def queue(b,work,out,workers,arms):
    path=out/f'{b}_predictions.jsonl';saved={(r['id'],r['method']):r for r in lines(path)}
    for a in arms:
        for c in work:
            key=c['id'],a
            if key not in saved:
                r=reuse(b,c,a)
                if r:append(path,r);saved[key]=r
    for attempt in (1,2):
        for a in arms:
            jobs=[c for c in work if saved.get((c['id'],a),{}).get('status')!='complete' and saved.get((c['id'],a),{}).get('attempt',0)<attempt]
            if not jobs:continue
            if a=='M':encoder('pgmem')
            with ThreadPoolExecutor(workers) as pool:
                futures=[pool.submit(trial,b,c,a,out,attempt) for c in jobs]
                for f in as_completed(futures):
                    r=f.result();append(path,r);saved[r['id'],a]=r
                    print(b,a,r['id'],r['status'],round(r.get('seconds',0),1),flush=True)
            dump(out/f'{b}_status.json',dict(attempted=len(saved),complete=sum(r['status']=='complete' for r in saved.values()),expected=len(work)*len(arms)))
            if all(saved[c['id'],a]['status']!='complete' for c in jobs):
                print('ALL FAILED',b,a,flush=True)
    return saved
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--check',action='store_true');p.add_argument('--prepare',action='store_true',help='prepare blind review and verify reuse; no network');p.add_argument('--bench',choices=['both','fingertip','mega'],default='both')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS));args=p.parse_args()
    out=args.out.resolve()
    if not out.is_relative_to(HERE/'runs') or out==HERE/'runs':raise ValueError('Output outside diagnose/runs')
    assert 1<=args.workers<=10
    m=read(HERE/'pilot_ids.json')
    for path,digest in m['source_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen source changed '+path)
    names=['fingertip','mega'] if args.bench=='both' else [args.bench]
    work={b:(finger_cases if b=='fingertip' else mega_cases)(set(m[b]['pilot_ids'])) for b in names}
    for b,cs in work.items():
        assert len(cs)==len(m[b]['pilot_ids'])
        for c in cs:
            assert len(c['history'])==len(c['donor_history'])
            assert length(format_evidence(b,[c['history'][i].text for i in pack(b,c['history'],bm25(c['history'],c['query']))]))<=BUDGET
            assert make_prompt(b,c,[]) and make_prompt(b,c,[h.text for h in c['history']])
        print(b,len(cs),'validated',flush=True)
    if args.check:return
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(manifest_sha256=sha(HERE/'pilot_ids.json'),protocol_sha256=sha(HERE/'protocol.json'),model='Nex-N2.6-W8A8',effort='none',arms=args.arms,evidence_budget=BUDGET,H_auto='same-model blind selector; manual H pending')
    if (out/'config.json').exists() and read(out/'config.json')!=cfg:raise ValueError('Run config changed')
    dump(out/'config.json',cfg)
    for b,cs in work.items():
        dump(out/f'{b}_blind_review.json',[{'id':c['id'],'query':c['query'],'history':[{'number':i+1,'record':h.text} for i,h in enumerate(c['history'])]} for c in cs])
        dump(out/f'{b}_donors.json',[{'id':c['id'],'user_id':str(c['user_id']),'donor':c['donor'],'similarity':c['similarity'],'donor_ids':c['donor_ids']} for c in cs])
    if args.prepare:
        counts={b:{a:sum(reuse(b,c,a) is not None for c in cs) for a in ('E','R')} for b,cs in work.items()}
        dump(out/'offline_preflight.json',{'status':'prepared','reuse_verified':counts,'network_calls':0,'cases':{b:len(cs) for b,cs in work.items()}})
        print('Prepared',counts,flush=True)
        return
    use_model('Nex-N2.6-W8A8')
    probe=phase('Reply only 1','none',30,temperature=0)
    dump(out/'probe.json',dict(status=probe['status'],answer=probe.get('answer'),http_status=probe.get('http_status')))
    if probe['status']!='complete' or probe.get('answer','').strip()!='1':raise RuntimeError('Nex 2.6 health probe failed')
    for b,cs in work.items():queue(b,cs,out,args.workers,args.arms)
    dump(out/'status.json',dict(status='generated',benches=names,human_H='pending manual selection'))
if __name__=='__main__':main()

