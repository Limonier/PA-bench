"""Freeze 50 within-person stable/change pairs from Twin-2K-500 Wave Split."""
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'isolated_abcd'))
from dataio import choices,rows,twin

SEED='wave-mem0-100-v1'

def rank(*parts):
    return hashlib.sha256('|'.join((SEED,*map(str,parts))).encode()).hexdigest()

def family(q):
    qid=q['qid']
    if qid.startswith('QID9_'):return 'purchase'
    if qid.startswith('QID288#'):return 'benefit'
    if qid.startswith('QID289#'):return 'risk'
    return None

def main():
    root=ROOT/'data'
    candidates=collections.defaultdict(lambda:collections.defaultdict(list))
    for u,_,q,early,late in twin(root,wave=True):
        f=family(q)
        if f:
            candidates[u][f].append(dict(question=q,early=early,late=late))
    selected=[]
    used=set()
    # Equal numbers of unchanged and changed answers within the same user
    # and same question family. Balance upward/downward changes in each family.
    for f,quota in [('purchase',25),('benefit',12),('risk',13)]:
        for direction,dquota in [(1,quota//2),(-1,quota-quota//2)]:
            n=0
            for u in sorted(candidates,key=lambda u:rank(f,direction,u)):
                if u in used:continue
                values=candidates[u].get(f,[])
                stable=[v for v in values if v['early']==v['late']]
                changed=[v for v in values if (v['late']-v['early'])*direction >= (1 if f=='purchase' else 2)]
                if not stable or not changed:continue
                # At least six same-domain Wave-4 non-target records available:
                # for risk/benefit the other related family is also eligible.
                relevant=values if f=='purchase' else candidates[u]['risk']+candidates[u]['benefit']
                if len(relevant)<8:continue
                pair=[min(stable,key=lambda x:rank(u,x['question']['qid'],'stable')),
                      min(changed,key=lambda x:rank(u,x['question']['qid'],'changed'))]
                for label,v in zip(('stable','changed'),pair):
                    selected.append(dict(id=f'{label}-{len(selected)+1:03}',user=u,family=f,stratum=label,**v))
                used.add(u);n+=1
                if n==dquota:break
            assert n==dquota,(f,direction,n)
    assert len(selected)==100 and len(used)==50
    by_user=collections.defaultdict(list)
    for t in selected:by_user[t['user']].append(t)
    histories={}
    for r in rows(list((root/'twin/wave_split/chunks').glob('*.parquet')),
                  ['pid','wave1_3_persona_json','wave4_Q_wave1_3_A','wave4_Q_wave4_A']):
        u=str(r['pid'])
        if u not in used:continue
        def material(doc):
            return [dict(q,answer=q['options'][y]) for q,y in choices(doc)]
        early_base=material(r['wave1_3_persona_json'])
        early_retest=material(r['wave4_Q_wave1_3_A'])
        late_retest=material(r['wave4_Q_wave4_A'])
        targets=by_user[u]; held={t['question']['qid'] for t in targets}; f=targets[0]['family']
        # Later evidence is restricted to the decision family and does not
        # include either target's Wave-4 answer.
        allowed=('purchase',) if f=='purchase' else ('risk','benefit')
        later=[x for x in late_retest if family(x) in allowed and x['qid'] not in held]
        assert len(later)>=6 and not any(x['qid'] in held for x in later)
        histories[u]=dict(early_nonrepeated=early_base,early_repeated=early_retest,
                          later_related_candidates=later,heldout_qids=sorted(held))
    assert len(histories)==50
    for name,payload in [('targets.json',dict(protocol=SEED,targets=selected)),
                         ('history_candidates.json',dict(protocol=SEED,users=histories))]:
        dest=HERE/name
        if dest.exists():assert json.loads(dest.read_text(encoding='utf8'))==payload
        else:dest.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print('selected',collections.Counter((t['family'],t['stratum']) for t in selected))
    print('users',len(histories),'later candidates',collections.Counter(len(x['later_related_candidates']) for x in histories.values()))

if __name__=='__main__':main()
