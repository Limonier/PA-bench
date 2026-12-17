"""Chronological, single-user experiment. Arguments and data format in README.md."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from main import events,profile,reader
from main.attention import Policy
from main.client import ROOT,Client

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def save(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    temp.replace(path)

def simulate(data,call,folder,policy,*,train,budget,penalty,lr,seed,initial=None,skip=0):
    state = initial or {"history":[],"events":[],"profile":{"traits":[],"audit":[]}}
    seen = {r["id"] for r in state["history"]}
    question_ids = set()
    rng = np.random.default_rng(seed)
    for n,batch in enumerate(data["batches"][skip:],skip+1):
        records = batch["records"]
        if not records or any(not isinstance(r["id"],str) or not isinstance(r["text"],str) for r in records):
            raise ValueError("a batch needs original records with string id and text")
        ids = {r["id"] for r in records}
        if len(ids)!=len(records) or ids&seen:
            raise ValueError("duplicate record ID")
        log,updates = [],[]
        for q in batch.get("questions",[]):
            if q["id"] in question_ids: raise ValueError("duplicate question ID")
            question_ids.add(q["id"])
            question = {k:q[k] for k in ("text","options","metric") if k in q}
            evidence,trace,cost,grad = policy.select(question,state,rng,train,budget)
            pred = reader.answer(call,question,state["profile"]["traits"],evidence)
            result = reader.score(question,pred,q["gold"])
            entry = dict(id=q["id"],prediction=pred,gold=q["gold"],score=result,
                         trace=trace,evidence=evidence,reference_tokens=cost)
            if train:
                empty = reader.answer(call,question,state["profile"]["traits"],[]) if evidence else pred
                reward = result-reader.score(question,empty,q["gold"])-penalty*cost/budget
                updates.append(reward*grad)
                entry.update(empty_prediction=empty,reward=reward)
            log.append(entry)
        # No labels or updates enter a peer question's input.
        if updates: policy.w += lr*np.mean(updates,axis=0)
        new_events = events.update(call,state["events"],records)
        history = state["history"]+records
        new_profile = profile.build(call,profile.profile_input(new_events,history,state["profile"]))
        state = dict(history=history,events=new_events,profile=new_profile)
        save(folder/f"batch-{n:04}.json",dict(user=data["user"],state=state,predictions=log,weights=policy.w.tolist()))
        seen.update(ids)
    save(folder/"policy.json",policy.w.tolist())

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--run",required=True)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--policy",type=Path)
    parser.add_argument("--budget",type=int,default=256)
    parser.add_argument("--penalty",type=float,default=.02)
    parser.add_argument("--lr",type=float,default=.03)
    parser.add_argument("--seed",type=int,default=42)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+",args.run) or args.budget<=0 or args.penalty<0 or args.lr<=0:
        parser.error("invalid run name or training configuration")
    data = read(args.input)
    if not data["batches"]: parser.error("empty input")
    policy = Policy(read(args.policy) if args.policy else None)
    folder = ROOT/"runs"/args.run
    folder.mkdir(parents=True,exist_ok=False)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    save(folder/"config.json",dict(config,input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
         prompt_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"prompts").glob("*.md")}))
    call = Client()
    try:
        simulate(data,call,folder,policy,train=args.train,budget=args.budget,penalty=args.penalty,lr=args.lr,seed=args.seed)
    finally:
        save(folder/"calls.json",call.calls)

if __name__ == "__main__": main()
