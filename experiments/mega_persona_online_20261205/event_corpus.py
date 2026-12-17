"""Build ten new users' event-only memory with the frozen V2 generator."""
import concurrent.futures as cf
import getpass
import hashlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import online
from online import read,save,record,size,graph_stats
from main import events

SOURCE=online.OUT
OUT=SOURCE.parent/"event-corpus-15"
OLD={"1448","22","1108","3","320"}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"manifest.json"
    if path.exists(): return read(path)
    current=read(SOURCE/"dataset.json")
    dataset=read(Path(__file__).resolve().parents[2]/"mega_stratified150"/"dataset.json")
    users=sorted((u for u,h in dataset["histories"].items() if u not in OLD|set(current["users"]) and len(h) in (416,420)),
                 key=lambda u:hashlib.sha256(("event-corpus-15|"+u).encode()).hexdigest())[:10]
    histories={u:dataset["histories"][u] for u in users}
    manifest=dict(existing=current["users"],new=users,histories={**current["histories"],**histories},checkpoints={})
    for u in current["users"]:
        manifest["checkpoints"][u]=[str(SOURCE/u/f"batch-{n:02}.json") for n in range(1,5)]
    for u in users:
        manifest["checkpoints"][u]=[str(OUT/u/f"batch-{n:02}.json") for n in range(1,5)]
    save(path,manifest)
    return manifest


class Corpus(online.Experiment):
    def __init__(self):
        self.manifest=prepare()
        self.lock=threading.Lock()
        self.calls=OUT/"calls.jsonl"

    def build_user(self,user):
        folder=OUT/user; folder.mkdir(exist_ok=True)
        history=[]; ledger=[]
        source=self.manifest["histories"][user]
        for n,indices in enumerate(np.array_split(np.arange(len(source)),4),1):
            path=folder/f"batch-{n:02}.json"
            if path.exists():
                saved=read(path); ledger=saved["state"]["events"]; history=saved["state"]["history"]; continue
            batch=[record(source[i]) for i in indices]
            started=time.monotonic()
            def call(role,data):
                result=self.call(role,data,dict(user=user,batch=n,phase="events"))
                return dict(events=[{k:r[k] for k in ("event","time","situation","action","related","sources")} for r in result["events"]])
            ledger=events.update(call,ledger,batch)
            history+=batch
            stats=dict(history_count=len(history),events_count=len(ledger),raw_words=size(history),event_words=size(ledger),
                       graph=graph_stats(ledger),event_seconds=time.monotonic()-started)
            save(path,dict(state=dict(history=history,events=ledger),stats=stats))
            print("built",user,n,stats,flush=True)
        return user

    def run(self):
        with cf.ThreadPoolExecutor(max_workers=10) as pool:
            jobs={pool.submit(self.build_user,u):u for u in self.manifest["new"]}
            for job in cf.as_completed(jobs):
                try: print("complete user",job.result(),flush=True)
                except Exception as exc: print("deferred",jobs[job],type(exc).__name__,str(exc)[:300],flush=True)
        result=report()
        if result["ready"]!=15: raise RuntimeError("event corpus incomplete")
        save(OUT/"complete.json",result)


def report():
    m=prepare()
    result={}
    for u,files in m["checkpoints"].items():
        paths=[Path(f) for f in files]
        count=sum(p.exists() for p in paths)
        if count==4:
            state=read(paths[-1])["state"]
            assert {s for e in state["events"] for s in e["sources"]}=={r["id"] for r in m["histories"][u]}
            result[u]=dict(batches=count,history=len(state["history"]),events=len(state["events"]),graph=graph_stats(state["events"]))
        else: result[u]=dict(batches=count,history=len(m["histories"][u]))
    return dict(ready=sum(r["batches"]==4 for r in result.values()),expected=15,users=result)


def main():
    prepare()
    if "--report" in sys.argv: print(report()); return
    if "--worker" in sys.argv: Corpus().run(); return
    if "--supervise" in sys.argv:
        import msvcrt
        with (OUT/"supervisor.lock").open("a+b") as lock:
            lock.seek(0)
            if not lock.read(1): lock.write(b"0"); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: return
            while not (OUT/"complete.json").exists():
                r=subprocess.run([sys.executable,"-Bu",str(Path(__file__).resolve()),"--worker"],
                                 creationflags=subprocess.CREATE_NO_WINDOW,stdout=sys.stdout,stderr=sys.stderr)
                print("worker exit",r.returncode,time.strftime("%Y-%m-%d %H:%M:%S"),flush=True)
                if not (OUT/"complete.json").exists(): time.sleep(60)
        return
    if not os.environ.get("SII_QWEN_KEY"): os.environ["SII_QWEN_KEY"]=getpass.getpass("SII_QWEN_KEY: ")
    with (OUT/"supervisor.log").open("ab",buffering=0) as log:
        p=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),"--supervise"],stdin=subprocess.DEVNULL,
                           stdout=log,stderr=log,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
    print("supervisor PID",p.pid,flush=True)


if __name__=="__main__": main()
