"""Local paired, cross-template inference pilot. No network or gold in selector."""
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0,str(root/"isolated_abcd"))
from scorer import retrieve
torch.set_num_threads(6)
data = json.loads((root/"mega_stratified150/dataset.json").read_text(encoding="utf8"))
groups = defaultdict(list)
for t in data["targets"]:
    if t["stratum"] != "transfer":
        groups[(t["stratum"],t["question"]["qid"])].append(t)
# Two subjects per question variant, deterministic and blind to outcomes.
items = [t for group in groups.values() for t in sorted(group,key=lambda r:hashlib.sha256(r["id"].encode()).digest())[:2]]
def load(name,cls):
    return AutoTokenizer.from_pretrained(name,local_files_only=True),cls.from_pretrained(name,local_files_only=True).eval()
et,em = load(root/"digital_twin_methods/models/all-MiniLM-L6-v2",AutoModel)
rt,rm = load(root/"data/models/roberta-large",AutoModelForMaskedLM)
@torch.inference_mode()
def embed(strings):
    x=et(strings,padding=True,truncation=True,max_length=192,return_tensors="pt")
    h=em(**x).last_hidden_state
    m=x.attention_mask.unsqueeze(-1)
    return torch.nn.functional.normalize((h*m).sum(1)/m.sum(1))
def tokens(s):
    return rt.encode(s,add_special_tokens=False)
rows=[]
arms=["raw","profile_prefix","semantic","gate","semantic_matched"]
with zipfile.ZipFile(root/"mega_stratified150/results/mega150-qwen-v2/memory_intermediates.zip") as z, (out/"round2_predictions.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.writer(f)
    writer.writerow(["id","user","stratum","qid","gold","n_selected","selected_fact_indexes",*arms,*[a+"_tokens" for a in arms]])
    for t in items:
        q=t["question"]
        uid=t["user"]
        query=q["text"]+" "+" ".join(q["options"])
        hist={r["text"]:r["answer"] for r in data["histories"][uid]}
        raw=tokens("History: "+" ".join(k+" "+v for k,v in retrieve(hist,query,"bm25",2)))[:72]
        facts=[v["text"] for v in json.loads(z.read(f"profiles/mem0/{uid}.json"))["facts"] if v["text"].strip()]
        # Cheap shortlist, followed by frozen semantic ranking. Contrast sentence-level
        # relevance against resemblance to broadly applicable survey language.
        pool=[k for k,_ in retrieve(dict.fromkeys(facts,""),query,"bm25",16)]
        vec=embed([query,"General background information about a survey respondent."]+pool)
        rel=vec[2:]@vec[0]
        scores=rel-vec[2:]@vec[1]
        semantic=rel.argsort(descending=True).tolist()
        chosen=[i for i in scores.argsort(descending=True).tolist() if rel[i]>=.36 and scores[i]>=.12][:2]
        opts=" ".join(f"{chr(65+j)}. {s}" for j,s in enumerate(q["options"]))
        tail=tokens("\n"+q["text"]+" "+opts+" My choice is "+rt.mask_token+".")
        cap=min(96,510-len(raw)-len(tail))
        assert cap>=0
        def pack(strings):
            return tokens(" ".join(strings))[:cap]
        sel=pack([pool[i] for i in chosen])
        sem=pack([pool[i] for i in semantic])
        chunks=[[],pack(facts),sem,sel,sem[:len(sel)]]
        seq=[torch.tensor(rt.build_inputs_with_special_tokens(raw+c+tail)) for c in chunks]
        batch=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=rt.pad_token_id)
        with torch.inference_mode():
            logits=rm(batch,attention_mask=batch.ne(rt.pad_token_id)).logits
        codes=[tokens(" "+chr(65+j))[0] for j in range(len(q["options"]))]
        pred=logits[batch.eq(rt.mask_token_id)][:,codes].argmax(1).tolist()
        row=[t["id"],uid,t["stratum"],q["qid"],t["gold"],len(chosen),",".join(str(facts.index(pool[i])) for i in chosen),*pred,*map(len,chunks)]
        writer.writerow(row)
        f.flush()
        rows.append(row)
print("completed",len(rows),flush=True)
