import concurrent.futures
import json
import re
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
mega = out.parents[1] / "mega_stratified150"
sys.path.insert(0, str(mega))
from transport import ask

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

data = read(mega/"dataset.json")
targets = {t["id"]:t for t in data["targets"]}
rows = read(out/"results.json")
old = {q["id"]:q for q in read(mega/"results/mega150-qwen-v2/completion_recovery/answers_by_question.json")["questions"]}
print("old BM25 top8 medium same items:", [old[r["id"]]["methods"]["BM25"]["correct"] for r in rows],flush=True)
dest = out/"nex_none"
dest.mkdir(exist_ok=True)
def run(pair):
    r, arm = pair
    path = dest/(r["id"]+"_"+arm+".json")
    if path.exists(): return
    t = targets[r["id"]]
    h = {v["id"]:v for v in data["histories"][r["user"]]}
    docs = [h[i]["text"]+" Response: "+h[i]["answer"] for i in r["arms"][arm]["ids"]]
    q = t["question"]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q["options"])]
    prompt = "Predict this respondent's actual answer using their previous survey responses. Return only the option letter.\nPrevious responses:\n"+"\n".join(docs)+"\nCurrent question: "+q["text"]+"\n"+"\n".join(f"({a}) {v}" for a,v in zip(letters,q["options"]))
    res = ask(prompt,"none")
    m = re.fullmatch(r"\s*\(?([A-Z])\)?[.]?\s*",res["answer"])
    pred = letters.index(m[1]) if m and m[1] in letters else None
    path.write_text(json.dumps(dict(prompt=prompt,result=res,pred=pred,gold=t["gold"]),indent=2),encoding="utf8")
jobs = [(r,a) for r in rows for a in r["arms"]]
run(jobs[0])
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(run,jobs[1:]))
for a in rows[0]["arms"]:
    values = [read(dest/(r["id"]+"_"+a+".json")) for r in rows]
    print(a,sum(v["pred"]==v["gold"] for v in values),sum(v["pred"] is not None for v in values))
