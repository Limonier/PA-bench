"""Four-stage, shared-policy Mega-Study experiment with durable per-question updates."""
import concurrent.futures as cf
import getpass
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
import numpy as np
from main import events, profile, reader
from main.attention import Policy,bm25,tokens,render
from main.client import Client
from run import read,save

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"runs"/"five-online"
BUDGET=256
LR=.02
PENALTY=.02
EXPLORATION=.15
SAMPLE=40
WORKERS=10
SEED=42
TIMEOUT_LIMIT=3


class QuestionTimeout(RuntimeError):
    pass


def timeout_counts(path):
    counts=Counter()
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            try: info=json.loads(line)
            except json.JSONDecodeError: continue
            context=info.get("context") or {}
            if info.get("role")=="answer" and info.get("error")=="TimeoutError" and "question_id" in context:
                counts[(context["batch"],context["user"],context["question_id"])]+=1
    return counts


def qdata(row):
    return {"text":row["text"],"options":row["options"]}


def record(row):
    return {"id":row["id"],"text":json.dumps({k:row[k] for k in ("text","options","answer")},ensure_ascii=False)}


def rng_for(*parts):
    seed=int(hashlib.sha256("|".join(map(str,parts)).encode()).hexdigest()[:16],16)
    return np.random.default_rng(seed)


def sample(rows,state,user,n):
    rng=rng_for(SEED,user,n)
    docs=[e["situation"] for e in state["events"]]
    ranked=sorted(rows,key=lambda r:float(np.max(bm25(r["text"],docs),initial=0)))
    selected=[]
    for group in np.array_split(np.arange(len(ranked)),3):
        selected.extend(int(i) for i in rng.choice(group,min(10,len(group)),replace=False))
    remaining=list(set(range(len(ranked)))-set(selected))
    selected.extend(int(i) for i in rng.choice(sorted(remaining),min(SAMPLE-len(selected),len(remaining)),replace=False))
    rng.shuffle(selected)
    return [ranked[i] for i in selected]


def size(value):
    return len(tokens(render(value)))


def graph_stats(rows):
    result={}
    for kind in ("support","conflict"):
        links={r["event"]["id"]:set(r["related"][kind]) for r in rows}
        seen=set(); clusters=[]
        for i in links:
            if i in seen or not links[i]: continue
            stack=[i]; component=set()
            while stack:
                j=stack.pop()
                if j in component: continue
                component.add(j); stack.extend(links[j]-component)
            seen.update(component); clusters.append(len(component))
        result[kind]=dict(edges=sum(map(len,links.values()))//2,clusters=len(clusters),linked_events=len(seen),largest=max(clusters,default=0))
    return result


class Experiment:
    def __init__(self):
        self.data=read(OUT/"dataset.json")
        self.users=self.data["users"]
        self.client=Client()
        self.lock=threading.Lock()
        self.path=OUT/"training.json"
        self.training=read(self.path) if self.path.exists() else dict(initial=Policy().w.tolist(),weights=Policy().w.tolist(),updates=[])
        self.policy=Policy(self.training["weights"])
        self.calls=OUT/"calls.jsonl"
        self.timeouts=timeout_counts(self.calls)
        self.skip_path=OUT/"skipped.json"
        self.skipped=read(self.skip_path) if self.skip_path.exists() else []

    def skip_if_exhausted(self,n,user,rid):
        key=(n,user,rid)
        with self.lock:
            count=self.timeouts[key]
            if count<TIMEOUT_LIMIT:
                return False
            if not any((r["batch"],r["user"],r["id"])==key for r in self.skipped):
                self.skipped.append(dict(batch=n,user=user,id=rid,reason="timeout_limit",timeouts=count))
                save(self.skip_path,self.skipped)
                print("skipped after timeouts",n,user,rid,count,flush=True)
            return True

    def call(self,role,data,context,effort="none",temperature=0):
        # One successful validated construction is used per batch. Transport failures are retried.
        for attempt in range(3):
            key=(context.get("batch"),context.get("user"),context.get("question_id"))
            if role=="answer" and self.skip_if_exhausted(*key):
                raise QuestionTimeout("question reached timeout limit")
            local=Client()
            try:
                return local(role,data,temperature=temperature,context=context,answer_effort=effort,
                             timeout=600 if role!="answer" or attempt else 300,format_variant=attempt)
            except (OSError,RuntimeError,ValueError,KeyError) as exc:
                if attempt==2: raise
                time.sleep(3*(attempt+1))
            finally:
                with self.lock,self.calls.open("a",encoding="utf8") as f:
                    for info in local.calls:
                        f.write(json.dumps(info,ensure_ascii=False)+"\n")
                        if role=="answer" and info.get("error")=="TimeoutError":
                            self.timeouts[key]+=1

    def answer(self,user,n,rid,arm,q,traits,evidence,effort):
        # Full immutable input fingerprint prevents reuse across distinct policy arms or model settings.
        signature=hashlib.sha256(render([q,traits,evidence,effort]).encode()).hexdigest()[:24]
        folder=OUT/user/"answers"; folder.mkdir(parents=True,exist_ok=True)
        path=folder/(f"{n}-{rid}-{signature}.json")
        if path.exists():
            value=read(path)
            if type(value["prediction"]) is int and 0<=value["prediction"]<len(q["options"]):
                return value["prediction"]
        context=dict(user=user,batch=n,question_id=rid,arm=arm,input_sha=signature)
        pred=reader.answer(lambda role,data:self.call(role,data,context,effort),q,traits,evidence)
        save(path,dict(prediction=pred,input_sha=signature,context=context))
        return pred

    def build(self,user,n,state,rows,feedback):
        folder=OUT/user; folder.mkdir(exist_ok=True)
        cp=folder/f"batch-{n:02}.json"
        if cp.exists(): return read(cp)["state"]
        records=[record(r) for r in rows]
        start=time.monotonic()
        ep=folder/f"events-{n:02}.json"
        def event_call(role,data):
            result=self.call(role,data,dict(user=user,batch=n,phase="events"))
            return dict(events=[{k:r[k] for k in ("event","time","situation","action","related","sources")} for r in result["events"]])
        if ep.exists():
            saved=read(ep); ledger=saved["ledger"]; event_seconds=saved["seconds"]
        else:
            ledger=events.update(event_call,state["events"],records)
            event_seconds=time.monotonic()-start
            save(ep,dict(ledger=ledger,seconds=event_seconds))
        history=state["history"]+records
        payload=profile.profile_input(ledger,history,state["profile"],feedback)
        start=time.monotonic()
        portrait=profile.build(lambda role,data,**kw:self.call(role,data,dict(user=user,batch=n,phase="profile"),**kw),payload)
        profile_seconds=time.monotonic()-start
        state=dict(history=history,events=ledger,profile=portrait)
        stats=dict(history_count=len(history),events_count=len(ledger),raw_words=size(history),event_words=size(ledger),
                   traits=len(portrait["traits"]),profile_words=size(portrait["traits"]),multi_source=sum(len(r["sources"])>1 for r in ledger),
                   graph=graph_stats(ledger),event_seconds=event_seconds,profile_seconds=profile_seconds)
        save(cp,dict(state=state,stats=stats,feedback=feedback))
        print("built",user,n,stats,flush=True)
        return state

    def train_round(self,n,states,batches,pool):
        selection=OUT/f"sample-{n:02}.json"
        if selection.exists(): chosen=read(selection)
        else:
            chosen=[dict(user=u,row=r) for u in self.users for r in sample(batches[u],states[u],u,n)]
            rng_for(SEED,n).shuffle(chosen)
            save(selection,chosen)
        done={(r["batch"],r["user"],r["id"]) for r in self.training["updates"]}
        remaining=[item for item in chosen if (n,item["user"],item["row"]["id"]) not in done
                   and not self.skip_if_exhausted(n,item["user"],item["row"]["id"])]
        def submit(item):
            user,r=item["user"],item["row"]; q=qdata(r); gold=r["options"].index(r["answer"])
            state=states[user]; version=len(self.training["updates"])
            evidence,trace,cost,grad=self.policy.select(q,state,rng_for(SEED,n,user,r["id"],version),True,BUDGET,exploration=EXPLORATION)
            def predict():
                traits=state["profile"]["traits"]
                pred=self.answer(user,n,r["id"],"selected",q,traits,evidence,"none")
                empty=self.answer(user,n,r["id"],"profile",q,traits,[],"none") if evidence else pred
                score=reader.score(q,pred,gold); base=reader.score(q,empty,gold)
                return dict(batch=n,user=user,id=r["id"],prediction=pred,gold=gold,score=score,empty_prediction=empty,empty_score=base,
                            reward=score-base-PENALTY*cost/BUDGET,reference_tokens=cost,trace=trace,evidence=evidence,selected_version=version),grad
            return pool.submit(predict)
        iterator=iter(remaining); pending={}
        failures=[]
        while True:
            while len(pending)<WORKERS:
                item=next(iterator,None)
                if item is None: break
                pending[submit(item)]=item
            if not pending: break
            jobs,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
            for job in jobs:
                item=pending.pop(job)
                try: row,grad=job.result()
                except Exception as exc:
                    if self.skip_if_exhausted(n,item["user"],item["row"]["id"]):
                        continue
                    failures.append(item); print("deferred",n,item["user"],item["row"]["id"],type(exc).__name__,str(exc)[:160],flush=True); continue
                update=row["reward"]*grad
                update*=min(1.,2./max(float(np.linalg.norm(update)),1e-12))
                self.policy.w+=LR*update
                row.update(update_version=len(self.training["updates"])+1,gradient=grad.tolist(),weights_after=self.policy.w.tolist())
                self.training["updates"].append(row); self.training["weights"]=self.policy.w.tolist()
                save(self.path,self.training)
                if row["update_version"]%10==0: print("trained",row["update_version"],flush=True)
        if failures: raise RuntimeError(f"round {n}: {len(failures)} unanswered")
        return {u:[r for r in self.training["updates"] if r["batch"]==n and r["user"]==u] for u in self.users}

    def final(self,states,pool):
        path=OUT/"final.json"; rows=read(path) if path.exists() else []
        done={r["id"] for r in rows}; initial=Policy(self.training["initial"])
        def predict(t):
            user=t["user"]; q=qdata(t["question"]); state=states[user]; traits=state["profile"]["traits"]
            evidence,trace,cost,_=self.policy.select(q,state,rng_for(SEED,t["id"]),False,BUDGET)
            base,base_trace,base_cost,_=initial.select(q,state,rng_for(SEED,t["id"]),False,BUDGET)
            p=self.answer(user,5,t["id"],"trained",q,traits,evidence,"medium")
            p0=self.answer(user,5,t["id"],"initial",q,traits,base,"medium") if evidence!=base else p
            return dict(id=t["id"],user=user,gold=t["gold"],prediction=p,initial_prediction=p0,
                        score=reader.score(q,p,t["gold"]),initial_score=reader.score(q,p0,t["gold"]),
                        cost=cost,initial_cost=base_cost,trace=trace,initial_trace=base_trace,changed=evidence!=base)
        jobs={pool.submit(predict,t):t for t in self.data["targets"] if t["id"] not in done
              and not self.skip_if_exhausted(5,t["user"],t["id"])}
        for job in cf.as_completed(jobs):
            try: row=job.result()
            except Exception as exc:
                if self.skip_if_exhausted(5,jobs[job]["user"],jobs[job]["id"]):
                    continue
                print("deferred final",jobs[job]["id"],type(exc).__name__,str(exc)[:160],flush=True); continue
            rows.append(row); save(path,rows)
            if len(rows)%10==0: print("final",len(rows),flush=True)
        skipped={r["id"] for r in self.skipped if r["batch"]==5}
        if {r["id"] for r in rows}|skipped!={t["id"] for t in self.data["targets"]}: raise RuntimeError("final answers incomplete")
        save(OUT/"trained_parameters.json",dict(initial=self.training["initial"],weights=self.training["weights"],updates=len(self.training["updates"])))
        save(OUT/"complete.json",dict(answers=len(rows),updates=len(self.training["updates"]),skipped_final=len(skipped),
                                      skipped_training=sum(r["batch"]<5 for r in self.skipped)))

    def run(self):
        states={u:dict(history=[],events=[],profile=dict(traits=[],audit=[])) for u in self.users}
        with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for n in range(1,5):
                batches={u:[self.data["histories"][u][i] for i in np.array_split(np.arange(len(self.data["histories"][u])),4)[n-1]] for u in self.users}
                feedback=self.train_round(n,states,batches,pool) if n>1 else {u:[] for u in self.users}
                futures={pool.submit(self.build,u,n,states[u],batches[u],feedback[u]):u for u in self.users}
                for future in cf.as_completed(futures): states[futures[future]]=future.result()
            self.final(states,pool)


def main():
    if "--worker" in sys.argv:
        Experiment().run(); return
    if "--supervise" in sys.argv:
        import msvcrt
        with (OUT/"supervisor.lock").open("a+b") as lock:
            lock.seek(0)
            if not lock.read(1): lock.write(b"0"); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: return
            while not (OUT/"complete.json").exists():
                result=subprocess.run([sys.executable,"-Bu",str(Path(__file__).resolve()),"--worker"],creationflags=subprocess.CREATE_NO_WINDOW)
                print("worker exit",result.returncode,time.strftime("%Y-%m-%d %H:%M:%S"),flush=True)
                if not (OUT/"complete.json").exists(): time.sleep(60)
        return
    for k in ("SII_QWEN_KEY","SII_NEX_KEY"):
        if not os.environ.get(k): os.environ[k]=getpass.getpass(k+": ")
    with (OUT/"supervisor.log").open("ab",buffering=0) as log:
        p=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),"--supervise"],stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                           creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
    print("supervisor PID",p.pid,flush=True)


if __name__=="__main__": main()
