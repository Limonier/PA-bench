"""Same frozen targets, same reader, empty and complete raw-history conditions."""
import concurrent.futures as cf
import getpass
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import online
from online import read,save,record,qdata,size,timeout_counts
from main import reader

SOURCE=online.OUT
OUT=SOURCE/"baselines"
ARMS={"empty":6,"full_history":7}


class Baselines(online.Experiment):
    def __init__(self):
        online.OUT=OUT
        self.data=read(SOURCE/"dataset.json")
        self.lock=threading.Lock()
        self.calls=OUT/"calls.jsonl"
        self.timeouts=timeout_counts(self.calls)
        self.skip_path=OUT/"skipped.json"
        self.skipped=read(self.skip_path) if self.skip_path.exists() else []

    def run(self):
        histories={u:[{"source":r["id"],"text":record(r)["text"]} for r in rows]
                   for u,rows in self.data["histories"].items()}
        with cf.ThreadPoolExecutor(max_workers=10) as pool:
            for arm,n in ARMS.items():
                path=OUT/f"{arm}.json"
                rows=read(path) if path.exists() else []
                done={r["id"] for r in rows}
                def predict(t):
                    u=t["user"]; q=qdata(t["question"])
                    evidence=histories[u] if arm=="full_history" else []
                    start=time.monotonic()
                    pred=self.answer(u,n,t["id"],arm,q,[],evidence,"medium")
                    return dict(id=t["id"],user=u,prediction=pred,gold=t["gold"],score=reader.score(q,pred,t["gold"]),
                                history_count=len(evidence),reference_tokens=size(evidence),seconds=time.monotonic()-start)
                jobs={pool.submit(predict,t):t for t in self.data["targets"] if t["id"] not in done
                      and not self.skip_if_exhausted(n,t["user"],t["id"])}
                for job in cf.as_completed(jobs):
                    t=jobs[job]
                    try: row=job.result()
                    except Exception as exc:
                        if self.skip_if_exhausted(n,t["user"],t["id"]): continue
                        print("deferred",arm,t["id"],type(exc).__name__,str(exc)[:160],flush=True)
                        continue
                    rows.append(row); save(path,rows)
                    if len(rows)%10==0: print(arm,len(rows),flush=True)
                skipped={r["id"] for r in self.skipped if r["batch"]==n}
                if {r["id"] for r in rows}|skipped!={t["id"] for t in self.data["targets"]}:
                    raise RuntimeError(f"{arm}: unfinished questions")
        save(OUT/"complete.json",report())


def report():
    data=read(SOURCE/"dataset.json")
    skipped=read(OUT/"skipped.json") if (OUT/"skipped.json").exists() else []
    final=read(SOURCE/"final.json")
    result={}
    for arm,n in ARMS.items():
        rows=read(OUT/f"{arm}.json") if (OUT/f"{arm}.json").exists() else []
        results={r["id"]:r for r in rows}
        paired=[(r,results[r["id"]]) for r in final if r["id"] in results]
        result[arm]=dict(answered=len(rows),expected=len(data["targets"]),hits=sum(r["score"] for r in rows),
                         skipped=sum(r["batch"]==n for r in skipped),paired=len(paired),
                         paired_baseline_hits=sum(b["score"] for _,b in paired),paired_persona_hits=sum(a["score"] for a,_ in paired),
                         users={u:dict(answered=sum(r["user"]==u for r in rows),hits=sum(r["score"] for r in rows if r["user"]==u),
                                       skipped=sum(r["batch"]==n and r["user"]==u for r in skipped)) for u in data["users"]})
    return result


def main():
    OUT.mkdir(exist_ok=True)
    if "--report" in sys.argv:
        print(json.dumps(report(),ensure_ascii=False,indent=2)); return
    if "--worker" in sys.argv:
        Baselines().run(); return
    if "--supervise" in sys.argv:
        import msvcrt
        with (OUT/"supervisor.lock").open("a+b") as lock:
            lock.seek(0)
            if not lock.read(1): lock.write(b"0"); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: return
            while not (OUT/"complete.json").exists():
                r=subprocess.run([sys.executable,"-Bu",str(Path(__file__).resolve()),"--worker"],creationflags=subprocess.CREATE_NO_WINDOW)
                print("worker exit",r.returncode,time.strftime("%Y-%m-%d %H:%M:%S"),flush=True)
                if not (OUT/"complete.json").exists(): time.sleep(60)
        return
    if not os.environ.get("SII_NEX_KEY"): os.environ["SII_NEX_KEY"]=getpass.getpass("SII_NEX_KEY: ")
    with (OUT/"supervisor.log").open("ab",buffering=0) as log:
        p=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),"--supervise"],stdin=subprocess.DEVNULL,
                           stdout=log,stderr=log,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
    print("supervisor PID",p.pid,flush=True)


if __name__=="__main__": main()
