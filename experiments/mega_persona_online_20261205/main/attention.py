"""Local BM25 candidates, learned read gate and sequential REINFORCE ranking."""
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
    return score_documents(query,docs)

def score_documents(query,docs):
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
        rank = [-.15,1.,.2,-.2,0.,-.2,-.5,-.3]
        gate = [-1.2,1.5,1.5,-.8,-1.2,-.5,.5]
        self.w = np.array(weights if weights is not None else rank+gate,dtype=float)
        # Eight-weight checkpoints retain their original softmax STOP behavior.
        if self.w.shape not in ((8,),(15,)) or not np.isfinite(self.w).all():
            raise ValueError("invalid policy weights")

    def select(self, question, state, rng, train=False, budget=256, top=12, exploration=0.0):
        rows = state["events"]
        query = question["text"] if len(self.w)==15 else render(question)
        query_words = set(tokens(query))
        sims = bm25(query,[r["situation"]+" "+r["event"]["type"] for r in rows])
        seeds = np.argsort(-sims,kind="stable")[:top].tolist()
        if len(self.w)==15:
            seeds = [i for i in seeds if sims[i]>0]
        indices = set(seeds)
        for i in seeds:
            for k in ("support","conflict"):
                indices.update(j-1 for j in rows[i]["related"][k])
        sources = {r["id"]:r for r in state["history"]}
        raw_scores = {}
        if len(self.w)==15:
            ids = sorted(sources)
            raw_scores = dict(zip(ids,bm25(query,[sources[s]["text"] for s in ids])))
            raw_top = set(sorted(ids,key=lambda s:(-raw_scores[s],s))[:top])
            indices.update(i for i,row in enumerate(rows) if any(s in raw_top and raw_scores[s]>0 for s in row["sources"]))
        traits = set(tokens(" ".join(state["profile"]["traits"])))
        profile_overlap = len(query_words & traits)/max(len(query_words),1)
        candidates = {}
        for i in sorted(indices):
            row = rows[i]
            items = [(("event",i+1),{"event":i+1,"time":row["time"],"situation":row["situation"],"action":row["action"]})]
            items += [(("raw",j),{"source":j,"text":sources[j]["text"]}) for j in row["sources"]]
            for key,item in items:
                words = tokens(render(item))
                cost = max(1,len(words))
                similarity = raw_scores.get(key[1],sims[i]) if key[0]=="raw" else sims[i]
                feats = np.array([1,similarity/(1+similarity),min(len(row["related"]["support"]),5)/5,
                    min(len(row["related"]["conflict"]),5)/5,float(key[0]=="raw"),cost/budget,
                    len(set(words)&traits)/max(len(set(words)),1),0.])
                if key not in candidates or feats[1] > candidates[key][1][1]:
                    candidates[key] = (item,feats,cost,set(words))
        evidence,trace = [],[]
        spent,gradient = 0,np.zeros_like(self.w)
        covered = set()
        while True:
            keys = [k for k,v in candidates.items() if v[2]+spent<=budget]
            if not keys:
                trace.append({"action":"STOP","p":1.0})
                break
            features = [np.zeros(8)] # legacy STOP reference
            for k in keys:
                v = candidates[k]
                x = v[1].copy()
                x[-1] = len(v[3]&covered)/max(len(v[3]),1)
                features.append(x)
            matrix = np.stack(features)
            logits = matrix@self.w[:8]
            if len(self.w)==15:
                # STOP competes with a single read decision, independently of candidate count.
                features = np.array([1., max(matrix[1:,1]),
                    max(len(candidates[k][3]&query_words)/max(len(query_words),1) for k in keys),
                    profile_overlap, spent/budget, min(len(evidence)/4,1),
                    1-float(np.min(matrix[1:,-1]))])
                z = float(np.clip(features@self.w[8:],-40,40))
                base_prob = 1/(1+math.exp(-z))
                eps = exploration if train else 0.0
                read_prob = (1-eps)*base_prob + eps/2
                keep = bool(rng.random()<read_prob) if train else read_prob>.5
                gradient[8:] += ((float(keep)-read_prob)*(1-eps)*base_prob*(1-base_prob)
                                 /max(read_prob*(1-read_prob),1e-12))*features
                if not keep:
                    trace.append({"action":"STOP","p":1-read_prob})
                    break
                logits = logits[1:]
                probs = np.exp(logits-logits.max())
                probs /= probs.sum()
                base = probs.copy()
                probs = (1-eps)*base + eps/len(base)
                index = int(rng.choice(len(probs),p=probs) if train else logits.argmax())
                gradient[:8] += (1-eps)*base[index]/probs[index]*(matrix[index+1]-base@matrix[1:])
                trace.append({"action":keys[index],"p":float(read_prob*probs[index]),
                              "read_probability":read_prob})
                item,_,cost,words = candidates.pop(keys[index])
                evidence.append(item)
                covered.update(words)
                spent += cost
                continue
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
