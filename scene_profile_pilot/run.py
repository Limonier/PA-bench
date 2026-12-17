"""Mega transfer pilot. Run: python scene_profile_pilot/run.py"""
import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "mega_stratified150"
CACHE = DATA / "results/mega150-qwen-v2"
data = json.loads((DATA / "dataset.json").read_text(encoding="utf8"))
answers = json.loads((CACHE / "completion_recovery/answers_by_question.json").read_text(encoding="utf8"))
raw = {r["id"]: r["methods"]["BM25"]["option_index"] for r in answers["questions"]}
items = sorted((t for t in data["targets"] if t["stratum"] == "transfer"), key=lambda t: t["user"])
assert len(items) == len({t["user"] for t in items}) == 50
assert len({t["question"]["text"] for t in items}) == 1
# Comparable facets of the consumer-minimalism profile. Use only sources retained by Mem0.
profiles = []
with zipfile.ZipFile(CACHE / "memory_intermediates.zip") as z:
    for t in items:
        user = t["user"]
        facts = json.loads(z.read(f"profiles/mem0/{user}.json"))["facts"]
        ids = {i for f in facts for i in f["sources"]}
        profile = {}
        for r in data["histories"][user]:
            if r["id"] in ids and r["qid"].startswith("QID35#") and r["answer"] in r["options"]:
                assert len(r["options"]) == 5
                profile[r["qid"]] = r["options"].index(r["answer"]) - 2
        profiles.append(profile)
keys = sorted(set.union(*(set(p) for p in profiles)))
X = np.array([[p.get(k, 0) for k in keys] for p in profiles])
selected = [j for j,k in enumerate(keys) if re.search(r"sparse|simplicity in design|visually empty", k, re.I)]
assert selected
rng = np.random.default_rng(20261201)
random_subset = sorted(rng.choice(len(keys), len(selected), replace=False))
y = np.array([t["gold"] + 1 for t in items])
base = np.array([raw[t["id"]] for t in items])
assert all(answers_row["options"][answers_row["methods"]["BM25"]["option_index"]-1] == answers_row["methods"]["BM25"]["answer"] for answers_row in answers["questions"] if answers_row["id"] in {t["id"] for t in items})
pred = {"cached_BM25": base.copy()}
fold_id = np.zeros(len(y), int)
for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
    fold_id[test] = fold
    for name,cols in [("raw_calibrated",[]),("all_facets",list(range(len(keys)))),("random_equal_size",random_subset),("selected",selected)]:
        features = np.column_stack([base, X[:,cols]])
        # Same learner and regularization in every arm. Predict 1..7 ordinal response.
        model = Ridge(alpha=10).fit(features[train],y[train])
        def predict(rows):
            return np.clip(np.rint(model.predict(rows)),1,7).astype(int)
        pred.setdefault(name,np.zeros_like(y))[test] = predict(features[test])
        if name == "selected":
            donor = np.column_stack([base[test], X[np.roll(test,1)][:,cols]])
            pred.setdefault("donor_selected",np.zeros_like(y))[test] = predict(donor)
with (OUT/"predictions.csv").open("w",newline="",encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["id","user","fold","gold",*pred])
    for i,t in enumerate(items):
        writer.writerow([t["id"],t["user"],fold_id[i],y[i],*(v[i] for v in pred.values())])
boot = rng.integers(0,len(y),(10000,len(y)))
summary = {}
for name,v in pred.items():
    diff = (pred["selected"]==y).astype(int) - (v==y)
    error_diff = abs(pred["selected"]-y) - abs(v-y)
    summary[name] = dict(mae_delta_ci=np.quantile(error_diff[boot].mean(axis=1),[.025,.975]).tolist(),hits=int(sum(v==y)),mae=float(np.mean(abs(v-y))),fixed=int(sum(diff==1)),broken=int(sum(diff==-1)),selected_minus_arm_ci=np.quantile(diff[boot].mean(axis=1),[.025,.975]).tolist())
result = dict(users=len(y),dimensions=keys,selected=[keys[j] for j in selected],random=[keys[j] for j in random_subset],summary=summary)
(OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(json.dumps(summary))

