"""Freeze 150 targets, retaining historical options and observed selections."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'isolated_abcd'))
from dataio import choices, mega, rows

def rank(s):
    return hashlib.sha256(('mega150-v1|'+s).encode()).hexdigest()

def norm(s):
    return re.sub(r'[^a-z0-9 ]', '', s.lower()).strip()

def main():
    records = {}
    for r in rows(list((ROOT/'data/twin/full_persona/chunks').glob('*.parquet')), ['pid','persona_json']):
        records[str(r['pid'])] = [dict(q, answer=q['options'][y]) for q,y in choices(r['persona_json'])]
    minimal = list(mega(ROOT/'data',['consumer_minimalism']))
    context = list(mega(ROOT/'data',['context_effects']))
    by = {}
    for u,s,q,y in minimal:
        by.setdefault(u,[]).append((s,q,y))
    users = sorted(set(by)&set(records),key=rank)[:50]
    targets = []
    def add(u,s,q,y,group,refs):
        targets.append(dict(id=f'{group}-{len(targets)+1:03}', user=u, study=s, stratum=group, question=q, gold=y, evidence_ids=refs))
    for u in users:
        hist = records[u]
        repeat = sorted([v for v in by[u] if v[1]['qid'].startswith('QID36#')],key=lambda v:rank(u+v[1]['qid']))[0]
        s,q,y = repeat
        refs = [r['qid'] for r in hist if r['qid'].startswith('QID35#') and norm(r['qid'].split('#',1)[1])==norm(q['qid'].split('#',1)[1])]
        assert len(refs)==1
        add(u,s,q,y,'repeat',refs)
        s,q,y = next(v for v in by[u] if v[1]['qid']=='QID25')
        refs = [r['qid'] for r in hist if r['qid'].startswith('QID35#') and any(k in r['qid'].lower() for k in ('visually','simplicity','aesthetic'))]
        assert len(refs)>=3
        add(u,s,q,y,'transfer',refs)
    candidates = {}
    for u,s,q,y in context:
        if u not in users and u in records:
            candidates.setdefault(u,[]).append((s,q,y))
    counts=Counter()
    used=set()
    for u in sorted(candidates,key=rank):
        s,q,y=min(candidates[u],key=lambda v:(counts[v[1]['qid']],rank(u+v[1]['qid'])))
        add(u,s,q,y,'novel',[])
        counts[q['qid']]+=1
        used.add(u)
        if len(used)==50:break
    assert Counter(t['stratum'] for t in targets)=={'repeat':50,'transfer':50,'novel':50}
    histories={}
    for u in set(t['user'] for t in targets):
        h=records[u]
        # Deliberate independent historical repeats are retained in L1.
        for i,r in enumerate(h):
            r['id']=f'H{i+1:03}'
        histories[u]=h
    for t in targets:
        assert not any(norm(r['text'])==norm(t['question']['text']) for r in histories[t['user']])
    dest=HERE/'dataset.json'
    payload=dict(protocol='mega150-v1',targets=targets,histories=histories)
    if dest.exists():assert json.loads(dest.read_text(encoding='utf8'))==payload
    else:dest.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    print(Counter(t['stratum'] for t in targets),len(histories),counts)

if __name__=='__main__':main()
