"""Freeze 100 distinct holdout questions per experimental user."""
from collections import defaultdict, Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from five_users import ROOT, USERS, OUT
from run import read, save

repo = ROOT.parents[1]
sys.path.insert(0, str(repo / "isolated_abcd"))
from dataio import mega

def norm(s):
    return re.sub(r"\W+", " ", s.casefold()).strip()

def rank(*values):
    return sha256("|".join(values).encode()).hexdigest()

def main():
    data = read(repo / "mega_stratified150/dataset.json")
    studies = sorted(p.name.split("-00000")[0] for p in (repo/"data/mega/data").glob("*.parquet"))
    by_user = defaultdict(lambda: defaultdict(list))
    for user, study, question, gold in mega(repo/"data", studies):
        if user in USERS:
            by_user[user][study].append(dict(id=f"final-{user}-{rank(study,question['qid'],question['text'])[:16]}",
                                            user=user,study=study,question=question,gold=gold))
    targets = []
    for user in USERS:
        seen = {norm(r["text"]) for r in data["histories"][user]}
        original = [t for t in data["targets"] if t["user"] == user]
        assert len(original) == 2
        for t in original:
            key = norm(t["question"]["text"])
            assert key not in seen
            seen.add(key)
        selected = list(original)
        groups = {s: sorted(rows,key=lambda t:rank(user,t["id"])) for s,rows in by_user[user].items()}
        while len(selected)<100:
            progressed = False
            for s in sorted(groups,key=lambda s:rank(user,s)):
                while groups[s]:
                    t = groups[s].pop()
                    key = norm(t["question"]["text"])
                    if key in seen:
                        continue
                    seen.add(key)
                    selected.append(t)
                    progressed = True
                    break
                if len(selected)==100:
                    break
            if not progressed:
                raise ValueError(f"{user}: only {len(selected)} distinct targets")
        targets.extend(selected)
        print(user,len(selected),dict(Counter(t["study"] for t in selected)))
    assert len({t["id"] for t in targets}) == 500
    dest = OUT/"final-targets-100.json"
    if dest.exists():
        assert read(dest) == targets
    else:
        save(dest,targets)

if __name__ == "__main__":
    main()
