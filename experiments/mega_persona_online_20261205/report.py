"""Summarize partial progress without imputing unavailable predictions."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from online import OUT,ROOT,read,save


def main():
    data=read(OUT/"dataset.json")
    users=data["users"]
    training=read(OUT/"training.json") if (OUT/"training.json").exists() else dict(updates=[],initial=[],weights=[])
    final=read(OUT/"final.json") if (OUT/"final.json").exists() else []
    skipped=read(OUT/"skipped.json") if (OUT/"skipped.json").exists() else []
    previous=ROOT.parent/"mega_persona_single_20261202"/"runs"/"five-users-four-batches"
    old=read(previous/"component_analysis.json")
    result=dict(users=users,rounds=[],final={},previous={})
    for n in range(1,5):
        builds={u:read(OUT/u/f"batch-{n:02}.json")["stats"] for u in users if (OUT/u/f"batch-{n:02}.json").exists()}
        rows=[r for r in training["updates"] if r["batch"]==n]
        result["rounds"].append(dict(round=n,built=len(builds),build_stats=builds,simulated=len(rows),expected=200 if n>1 else 0,
            skipped=sum(r["batch"]==n for r in skipped),
            correct=sum(r["score"] for r in rows),profile_correct=sum(r["empty_score"] for r in rows),
            helpful=sum(r["score"]>r["empty_score"] for r in rows),harmful=sum(r["score"]<r["empty_score"] for r in rows),
            zero_evidence=sum(r["reference_tokens"]==0 for r in rows),
            mean_cost=float(np.mean([r["reference_tokens"] for r in rows])) if rows else None,
            mean_reward=float(np.mean([r["reward"] for r in rows])) if rows else None))
    if training["weights"]:
        delta=np.array(training["weights"])-training["initial"]
        result["training"]=dict(updates=len(training["updates"]),nonzero_reward=sum(r["reward"]!=0 for r in training["updates"]),
            nonzero_update=sum(r["reward"]!=0 and any(r["gradient"]) for r in training["updates"]),
            max_abs_delta=float(np.max(abs(delta))),l2_delta=float(np.linalg.norm(delta)),initial=training["initial"],current=training["weights"])
    result["final"]=dict(answered=len(final),expected=len(data["targets"]),skipped=sum(r["batch"]==5 for r in skipped),trained_hits=sum(r["score"] for r in final),
        initial_hits=sum(r["initial_score"] for r in final),changed=sum(r["changed"] for r in final),
        helpful=sum(r["score"]>r["initial_score"] for r in final),harmful=sum(r["score"]<r["initial_score"] for r in final),
        trained_empty=sum(r["cost"]==0 for r in final),initial_empty=sum(r["initial_cost"]==0 for r in final),
        average_cost=float(np.mean([r["cost"] for r in final])) if final else None,
        initial_average_cost=float(np.mean([r["initial_cost"] for r in final])) if final else None)
    old_final=[v["batches"][-1] for v in old.values()]
    result["previous"]=dict(raw_words=sum(r["history_word_units"] for r in old_final),
        event_words=sum(r["event_word_units"] for r in old_final),events=sum(r["events"] for r in old_final),
        supports=sum(r["event_support_links"] for r in old_final),conflicts=sum(r["event_conflict_links"] for r in old_final))
    old_calls=[r for u in old for r in read(previous/u/"calls.json") if not r.get("error") and r.get("finish")=="stop" and "elapsed_seconds" in r]
    result["previous"]["successful_calls"]={}
    for role in ("events","profile","answer"):
        times=[r["elapsed_seconds"] for r in old_calls if r["role"]==role]
        result["previous"]["successful_calls"][role]=dict(count=len(times),mean_seconds=float(np.mean(times)) if times else None,
                                                           median_seconds=float(np.median(times)) if times else None)
    calls=OUT/"calls.jsonl"
    if calls.exists():
        logs=[]
        for line in calls.read_text(encoding="utf8").splitlines():
            try: logs.append(json.loads(line))
            except json.JSONDecodeError: continue
        result["calls"]={}
        for role in ("events","profile","answer"):
            for effort in (("none","medium") if role=="answer" else (None,)):
                group=[r for r in logs if r["role"]==role and r.get("answer_effort")==effort]
                ok=[r for r in group if not r.get("error") and r.get("finish")=="stop"]
                result["calls"][f"{role}-{effort}"]=dict(attempts=len(group),successful=len(ok),
                    mean_seconds=float(np.mean([r["elapsed_seconds"] for r in ok])) if ok else None,
                    median_seconds=float(np.median([r["elapsed_seconds"] for r in ok])) if ok else None,
                    errors=dict(Counter(r.get("error") for r in group if r.get("error"))))
    save(OUT/"progress.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
