"""Freeze four batches for user 1448, with pre-reveal simulated questions."""
import json
from pathlib import Path

p = Path(__file__).resolve().parent
d = json.loads((p.parents[1]/"mega_stratified150/dataset.json").read_text(encoding="utf8"))
user = "1448"
history = d["histories"][user]
targets = [t for t in d["targets"] if t["user"] == user]

def record(r):
    return {"id": r["id"], "text": json.dumps(
        {k: r[k] for k in ("text", "options", "answer")}, ensure_ascii=False)}

def question(r):
    return dict(id=r["id"], text=r["text"], options=r["options"],
                gold=r["options"].index(r["answer"]))

batches = []
for start in range(0, len(history), 104):
    rows = history[start:start+104]
    batches.append(dict(records=[record(r) for r in rows],
                        questions=[question(r) for r in rows]))
for target in targets:
    q = target["question"]
    row = dict(id=target["id"], text=q["text"], options=q["options"],
               answer=q["options"][target["gold"]])
    batches[-1]["records"].append(record(row))
    batches[-1]["questions"].append(question(row))
assert len(batches) == 4
assert len({r["id"] for b in batches for r in b["records"]}) == 418
assert all(len(b["questions"]) == len(b["records"]) for b in batches)
(p/"input-four.json").write_text(json.dumps(dict(user=user,batches=batches),
                                            ensure_ascii=False), encoding="utf8")
print("four batches:", [len(b["questions"]) for b in batches])
