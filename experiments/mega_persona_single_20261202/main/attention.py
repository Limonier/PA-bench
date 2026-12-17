"""Local BM25 candidates and linear sequential REINFORCE policy with STOP."""
import json
import math
import re
from collections import Counter
import numpy as np

def tokens(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+",re.sub(r"([\u3400-\u9fff])",r" \1 ",text.lower()))

def render(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"))

def bm25(query, texts):
    docs = [Counter(tokens(t)) for t in texts]
    avg = sum(d.total() for d in docs)/max(len(docs),1) or 1
    scores = np.zeros(len(docs))
    for word in set(tokens(query)):
        df = sum(word in d for d in docs)
        idf = math.log1p((len(docs)-df+.5)/(df+.5))
        for i,d in enumerate(docs):
            n = d[word]
            scores[i] += idf*2.2*n/(n+1.2*(.25+.75*d.total()/avg))
    return scores

class Policy:
    def __init__(self, weights=None):
        self.w = np.array(weights if weights is not None else [-.15,1.,.2,-.2,0.,-.2,-.5,-.3],dtype=float)
        if self.w.shape!=(8,) or not np.isfinite(self.w).all():
            raise ValueError("invalid policy weights")

    def select(self, question, state, rng, train=False, budget=256, top=12):
        rows = state["events"]
        query = render(question)
        sims = bm25(query,[r["situation"]+" "+r["event"]["type"] for r in rows])
        seeds = np.argsort(-sims,kind="stable")[:top].tolist()
        indices = set(seeds)
        for i in seeds:
            for k in ("support","conflict"):
                indices.update(j-1 for j in rows[i]["related"][k])
        sources = {r["id"]:r for r in state["history"]}
        traits = set(tokens(" ".join(state["profile"]["traits"])))
        candidates = {}
        for i in sorted(indices):
            row = rows[i]
            items = [(("event",i+1),{"event":i+1,"time":row["time"],"situation":row["situation"],"action":row["action"]})]
            items += [(("raw",j),{"source":j,"text":sources[j]["text"]}) for j in row["sources"]]
            for key,item in items:
                words = tokens(render(item))
                cost = max(1,len(words))
                feats = np.array([1,sims[i]/(1+sims[i]),min(len(row["related"]["support"]),5)/5,
                    min(len(row["related"]["conflict"]),5)/5,float(key[0]=="raw"),cost/budget,
                    len(set(words)&traits)/max(len(set(words)),1),0.])
                if key not in candidates or feats[1] > candidates[key][1][1]:
                    candidates[key] = (item,feats,cost,set(words))
        evidence,trace = [],[]
        spent,gradient = 0,np.zeros_like(self.w)
        covered = set()
        while True:
            keys = [k for k,v in candidates.items() if v[2]+spent<=budget]
            features = [np.zeros_like(self.w)] # STOP is the reference action
            for k in keys:
                v = candidates[k]
                x = v[1].copy()
                x[-1] = len(v[3]&covered)/max(len(v[3]),1)
                features.append(x)
            matrix = np.stack(features)
            logits = matrix@self.w
            probs = np.exp(logits-logits.max())
            probs /= probs.sum()
            a = int(rng.choice(len(probs),p=probs) if train else logits.argmax())
            gradient += matrix[a]-probs@matrix
            trace.append({"action":keys[a-1] if a else "STOP","p":float(probs[a])})
            if not a: break
            item,_,cost,words = candidates.pop(keys[a-1])
            evidence.append(item)
            covered.update(words)
            spent += cost
        return evidence,trace,spent,gradient
