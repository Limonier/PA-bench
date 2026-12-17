import json
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p.parents[1]/"mega_stratified150/dataset.json").read_text(encoding="utf8"))
user=next(t["user"] for t in d["targets"] if sum(q["user"]==t["user"] for q in d["targets"])>=2)
h=d["histories"][user]
targets=[t for t in d["targets"] if t["user"]==user]
def rec(r):
    return {"id":r["id"],"text":json.dumps({k:r[k] for k in ("text","options","answer")},ensure_ascii=False)}
b=[{"records":[rec(r) for r in h[i:i+24]]} for i in range(0,len(h),24)]
for t in targets:
    q=t["question"]
    b.append({"questions":[dict(id=t["id"],text=q["text"],options=q["options"],gold=t["gold"])],"records":[rec(dict(id=t["id"],text=q["text"],options=q["options"],answer=q["options"][t["gold"]]))]})
(p/"input.json").write_text(json.dumps(dict(user=user,batches=b),ensure_ascii=False),encoding="utf8")
print(user,len(h),[t["id"] for t in targets])
