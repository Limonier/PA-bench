"""Restart failed workers until the frozen experiment passes its on-disk audit."""
import getpass
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from five_users import ROOT, OUT, USERS, read, question
from main import reader
from run import save


def audit(data, user):
    folder = OUT / user
    issues = []
    def check(path, expected, simulation):
        if not path.exists():
            issues.append(f"missing {path.name}")
            return
        rows = read(path)
        if not isinstance(rows, list):
            issues.append(f"invalid {path.name}")
            return
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(expected):
            issues.append(f"{path.name}: missing={sorted(set(expected)-set(ids))}, extra={sorted(set(ids)-set(expected))}, duplicates={len(ids)-len(set(ids))}")
        for r in rows:
            if r["id"] not in expected:
                continue
            q, gold = expected[r["id"]]
            try:
                assert r["gold"] == gold
                assert type(r["prediction"]) is int and 0 <= r["prediction"] < len(q["options"])
                assert r["score"] == reader.score(q,r["prediction"],gold)
                if simulation:
                    assert type(r["empty_prediction"]) is int and 0 <= r["empty_prediction"] < len(q["options"])
                    assert r["empty_score"] == reader.score(q,r["empty_prediction"],gold)
                    assert abs(r["reward"] - (r["score"]-r["empty_score"]-.02*r["reference_tokens"]/256)) < 1e-8
            except (AssertionError, KeyError, TypeError, ValueError):
                issues.append(f"invalid answer {path.name}:{r['id']}")
    history = data["histories"][user]
    for n, indices in enumerate(np.array_split(np.arange(len(history)),4),1):
        if n < 4:
            expected = {r["id"]:(question(r),r["options"].index(r["answer"])) for r in (history[i] for i in indices)}
            check(folder/f"predictions-{n:02}.json",expected,True)
        if not (folder/f"batch-{n:02}.json").exists():
            issues.append(f"missing batch-{n:02}.json")
    targets = {t["id"]:(question(t["question"]),t["gold"]) for t in data["targets"] if t["user"]==user}
    check(folder/"final-predictions.json",targets,False)
    if not (folder/"summary.json").exists():
        issues.append("missing summary.json")
    return issues


def data_set():
    data = read(ROOT.parents[1]/"mega_stratified150"/"dataset.json")
    data["targets"] = read(OUT/"final-targets-100.json")
    return data


def supervise():
    import msvcrt
    with (OUT/"supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print("supervisor already running",flush=True)
            return
        data = data_set()
        attempt = 0
        print("supervisor started",os.getpid(),datetime.now().isoformat(),flush=True)
        while True:
            issues = {u:audit(data,u) for u in USERS}
            pending = [u for u in USERS if issues[u]]
            save(OUT/"audit-status.json",dict(time=datetime.now().isoformat(),attempt=attempt,complete=not pending,issues=issues))
            if not pending:
                subprocess.run([sys.executable,"-B",str(ROOT/"report_five.py")],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                print("AUDIT PASSED: all simulation and official answers",flush=True)
                return
            attempt += 1
            print(datetime.now().isoformat(),"worker attempt",attempt,pending,flush=True)
            result = subprocess.run([sys.executable,"-Bu",str(ROOT/"five_users.py"),*pending],creationflags=subprocess.CREATE_NO_WINDOW)
            print(datetime.now().isoformat(),"worker exit",result.returncode,flush=True)
            time.sleep(60)


def main():
    if "--audit" in sys.argv:
        print({u:audit(data_set(),u) for u in USERS})
        return
    if "--supervise" in sys.argv:
        supervise()
        return
    for k in ("SII_QWEN_KEY","SII_NEX_KEY"):
        if not os.environ.get(k):
            os.environ[k] = getpass.getpass(k+": ")
    with (OUT/"supervisor.log").open("ab",buffering=0) as log:
        p = subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),"--supervise"],
                             stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                             creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
    print("detached supervisor PID",p.pid,flush=True)


if __name__ == "__main__":
    main()
