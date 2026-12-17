import json
import statistics
from pathlib import Path

folder = Path(__file__).resolve().parent
rows = json.loads((folder/"results.json").read_text())
assert len(rows)==6 and len({r["id"] for r in rows})==6
report = {}
for k in (5,25):
    pairs = []
    overlaps = []
    for row in rows:
        arms = [row["arms"][method+str(k)] for method in ("bm25","lm")]
        sets = [set(a["ids"]) for a in arms]
        assert all(len(s)==k for s in sets)
        overlaps.append(len(sets[0] & sets[1]))
        pairs.append([a["pred"]==row["gold"] for a in arms])
    report[k] = dict(bm25=sum(a for a,b in pairs),lm=sum(b for a,b in pairs),
                     fixed=sum(b and not a for a,b in pairs),broken=sum(a and not b for a,b in pairs),
                     mean_overlap=statistics.mean(overlaps))
report["seconds_per_query"] = {name:statistics.mean(r[name] for r in rows) for name in ("bm25_seconds","selector_seconds")}
report["users"] = len({r["user"] for r in rows})
print(json.dumps(report,indent=2))
(folder/"summary.json").write_text(json.dumps(report,indent=2))
