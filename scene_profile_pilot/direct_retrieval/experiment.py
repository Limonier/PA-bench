"""Frozen two-user-per-stratum direct retrieval pilot, offline CPU."""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "mega_stratified150"))
from run import lexical

torch.set_num_threads(4)
model_path = ROOT / "data/models/roberta-large"
tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForMaskedLM.from_pretrained(model_path).eval()
data = json.loads((ROOT / "mega_stratified150/dataset.json").read_text(encoding="utf8"))
targets = [t for group in ("repeat","transfer","novel") for t in [x for x in data["targets"] if x["stratum"] == group][:2]]

def ids(text):
    return tok.encode(text,add_special_tokens=False)

@torch.inference_mode()
def score_docs(docs, suffix, labels):
    tail = ids(suffix)
    capacity = 510-len(tail)
    assert capacity > 0
    prompts,owners = [],[]
    for i,doc in enumerate(docs):
        tokens = ids(doc)
        for start in range(0,len(tokens),capacity):
            prompts.append([tok.bos_token_id]+tokens[start:start+capacity]+tail+[tok.eos_token_id])
            owners.append(i)
    scores = [[] for _ in docs]
    order = sorted(range(len(prompts)),key=lambda j:len(prompts[j]))
    choices = [ids(" "+v) for v in labels]
    assert all(len(v)==1 for v in choices)
    for start in range(0,len(order),8):
        js = order[start:start+8]
        batch = tok.pad({"input_ids":[prompts[j] for j in js]},return_tensors="pt")
        hidden = model.roberta(**batch).last_hidden_state
        at = torch.tensor([prompts[j].index(tok.mask_token_id) for j in js])
        logits = model.lm_head(hidden[torch.arange(len(js)),at])[:,[v[0] for v in choices]]
        for j,row in zip(js,logits.log_softmax(-1)):
            scores[owners[j]].append(row)
    return torch.stack([torch.stack(s).mean(0) for s in scores])

results = []
for t in targets:
    hist = data["histories"][t["user"]]
    docs = [r["text"]+" Response: "+r["answer"] for r in hist]
    q = t["question"]
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q["options"])])
    query = q["text"]+" "+" ".join(q["options"])
    menu = q["text"]+" "+" ".join(f"({a}) {v}" for a,v in zip(letters,q["options"]))
    start = time.monotonic()
    bm = [hist.index(r) for r in lexical(hist,query,k=25)]
    bm_sec = time.monotonic()-start
    start = time.monotonic()
    values = score_docs(docs," Question: "+menu+" Is this previous response relevant to predicting the choice? <mask>.",["Yes","No"])
    llm = sorted(range(len(hist)),key=lambda i:-float(values[i,0]-values[i,1]))[:25]
    llm_sec = time.monotonic()-start
    row = dict(id=t["id"],user=t["user"],n=len(hist),bm25_seconds=bm_sec,selector_seconds=llm_sec,arms={})
    for method,ranking in (("bm25",bm),("lm",llm)):
        for k in (5,25):
            indices = sorted(ranking[:k])
            document = "\n".join(docs[i] for i in indices)
            start = time.monotonic()
            logits = score_docs([document]," This person's next question: "+menu+" The option this person would choose is <mask>.",letters)
            row["arms"][method+str(k)] = dict(pred=int(logits.argmax()),ids=[hist[i]["id"] for i in indices],history_tokens=len(ids(document)),seconds=time.monotonic()-start)
    row["gold"] = t["gold"]
    results.append(row)
    (OUT/"results.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(t["id"],len(results),flush=True)
