import json,sys
from pathlib import Path
def summarize(root):
    read=lambda p:json.loads(p.read_text(encoding="utf8"))
    rows=[read(p) for p in sorted(root.glob("batch-*.json"))]
    calls=read(root/"calls.json")
    pred=[dict(id=q["id"],prediction_index=q["prediction"],gold_index=q["gold"],score=q["score"],empty_index=q["empty_prediction"],reward=q["reward"],evidence_count=len(q["evidence"])) for r in rows for q in r["predictions"]]
    out=dict(user=rows[0]["user"],prior_history=len(rows[0]["state"]["history"]),batches=len(rows),predictions=pred,hits=sum(q["score"] for q in pred),calls=len(calls),tokens=sum((c["usage"] or {}).get("total_tokens",0) for c in calls),traits_by_batch=[len(r["state"]["profile"]["traits"]) for r in rows],policy_changed=rows[0]["weights"]!=rows[-1]["weights"])
    (root/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
if __name__=="__main__": summarize(Path(sys.argv[1]))
