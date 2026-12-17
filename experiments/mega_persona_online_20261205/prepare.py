"""Freeze five previously unseen users and unique, disjoint 100-question holdouts."""
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path
from run import read, save

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
OUT=ROOT/"runs"/"five-online"
EXCLUDED={"1448","22","1108","3","320"}
sys.path.insert(0,str(REPO/"isolated_abcd"))
from dataio import mega


def norm(text):
    return re.sub(r"\W+"," ",text.casefold()).strip()


def rank(*items):
    return hashlib.sha256("|".join(items).encode()).hexdigest()


def main():
    data=read(REPO/"mega_stratified150"/"dataset.json")
    eligible=[u for u,h in data["histories"].items() if u not in EXCLUDED and len(h) in (416,420)]
    users=sorted(eligible,key=lambda u:rank("online-20261205",u))[:5]
    seen={u:{norm(r["text"]) for r in data["histories"][u]} for u in users}
    groups=defaultdict(lambda:defaultdict(list))
    studies=sorted(p.name.split("-00000")[0] for p in (REPO/"data/mega/data").glob("*.parquet"))
    for u,s,q,y in mega(REPO/"data",studies):
        if u in seen and norm(q["text"]) not in seen[u]:
            groups[u][s].append(dict(id="final-"+u+"-"+rank(s,q["qid"],q["text"])[:16],user=u,study=s,question=q,gold=y))
    targets=[]
    for u in users:
        selected=[]
        for s,rows in groups[u].items():
            rows.sort(key=lambda t:rank(u,t["id"]))
        while len(selected)<100:
            old=len(selected)
            for s in sorted(groups[u],key=lambda s:rank(u,s)):
                rows=groups[u][s]
                while rows:
                    t=rows.pop()
                    key=norm(t["question"]["text"])
                    if key not in seen[u]:
                        seen[u].add(key); selected.append(t); break
                if len(selected)==100: break
            if old==len(selected): raise ValueError(f"{u} lacks 100 disjoint targets")
        targets.extend(selected)
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(users=users,histories={u:data["histories"][u] for u in users},targets=targets)
    path=OUT/"dataset.json"
    if path.exists(): assert read(path)==result
    else: save(path,result)
    print(users,[len(result["histories"][u]) for u in users],len(targets))


if __name__=="__main__": main()
