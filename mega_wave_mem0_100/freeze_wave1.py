"""Freeze 100 Wave-1 to Wave-4 targets for a true two-update interval design."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from freeze import ROOT,rank,family,twin

HERE=Path(__file__).resolve().parent

def main():
    candidates=defaultdict(lambda:defaultdict(list))
    for u,_,q,old,new in twin(ROOT/'data',wave=True):
        group=family(q)
        if group in ('risk','benefit'):
            candidates[u][group].append(dict(question=q,early=old,late=new))
    selected=[]
    used=set()
    for group in ('risk','benefit'):
        for direction,quota in ((1,12),(-1,13)):
            count=0
            for u in sorted(candidates,key=lambda u:rank('wave1-v2',group,direction,u)):
                if u in used:continue
                rows=candidates[u].get(group,[])
                same=[r for r in rows if r['early']==r['late']]
                changed=[r for r in rows if (r['late']-r['early'])*direction>=2]
                if not same or not changed:continue
                for stratum,choices in [('stable',same),('changed',changed)]:
                    row=min(choices,key=lambda r:rank('wave1-v2',u,stratum,r['question']['qid']))
                    selected.append(dict(id=f'{stratum}-{len(selected)+1:03}',user=u,family=group,
                                         stratum=stratum,early_wave=1,late_wave=4,**row))
                used.add(u);count+=1
                if count==quota:break
            assert count==quota
    assert len(selected)==100 and len(used)==50
    payload=dict(protocol='wave-mem0-100-v2-full-interval',targets=selected,
                 chronology='Wave 1 and Wave 4 risk/benefit matrix; both targets in same matrix. History must be reconstructed from per-wave sources, including waves 2 and 3; do not treat grouped Wave Split order as chronological.')
    path=HERE/'targets_full_interval_v2.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==payload
    else:path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print('selected',Counter((r['family'],r['stratum']) for r in selected),'users',len(used))

if __name__=='__main__':main()
