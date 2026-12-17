import csv
import json
from pathlib import Path
from statistics import mean
out=Path(__file__).resolve().parent
rows=list(csv.DictReader((out/"round2_predictions.csv").open(encoding="utf8")))
arms=["raw","profile_prefix","semantic","gate","semantic_matched"]
result={}
for group in ["all","repeat","novel"]:
    rr=[r for r in rows if group=="all" or r["stratum"]==group]
    result[group]={"n":len(rr),"users":len({r["user"] for r in rr}),"qids":len({r["qid"] for r in rr}),"abstained":sum(r["n_selected"]=="0" for r in rr),"arms":{}}
    for arm in arms:
        result[group]["arms"][arm]={"hits":sum(r[arm]==r["gold"] for r in rr),"changed_vs_raw":sum(r[arm]!=r["raw"] for r in rr),"fixed_vs_raw":sum(r[arm]==r["gold"]!=r["raw"] for r in rr),"broken_vs_raw":sum(r[arm]!=r["gold"]==r["raw"] for r in rr),"mean_profile_tokens":round(mean(int(r[arm+"_tokens"]) for r in rr),2)}
print(json.dumps(result,indent=2))
(out/"round2_summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
