"""Build DPO preference pairs from observed downstream scores on fixed evidence."""
from main.client import messages
from main.profile import build,profile_input
from main.reader import answer,score
import json

def candidate_pair(call, state, future, count=3, margin=0.0):
    if not future or count<2 or margin<0:
        raise ValueError("need at least two candidates and held-out questions")
    data = profile_input(state["events"],state["history"],state.get("previous_profile",{"traits":[],"audit":[]}))
    candidates = []
    for _ in range(count):
        p = build(call,data,temperature=.7)
        scores = []
        for case in future:
            # Supply exactly the same evidence and question to every candidate reader.
            q = {k:case[k] for k in ("text","options","metric") if k in case}
            pred = answer(call,q,p["traits"],case["evidence"])
            scores.append(score(q,pred,case["gold"]))
        candidates.append({"profile":p,"scores":scores,"mean":sum(scores)/len(scores)})
    ranking = sorted(candidates,key=lambda x:x["mean"])
    best,worst = ranking[-1],ranking[0]
    pair = None
    if best["mean"]-worst["mean"]>margin:
        def completion(row):
            return [{"role":"assistant","content":json.dumps(row["profile"],ensure_ascii=False)}]
        pair = dict(prompt=messages("profile",data),chosen=completion(best),rejected=completion(worst))
    return candidates,pair
