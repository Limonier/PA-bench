from copy import deepcopy
from collections import Counter
import json
from .attention import score_documents, tokens

def relation_hints(previous, batch):
    # Keep source IDs separate from event IDs. Hints are candidates only.
    def situation(record):
        try:
            value = json.loads(record["text"])
            if isinstance(value,dict) and isinstance(value.get("text"),str):
                return value["text"]
        except ValueError:
            pass
        return record["text"]
    fresh = [situation(r) for r in batch]
    texts = [r["situation"] for r in previous] + fresh
    docs = [Counter(tokens(text)) for text in texts]
    hints = []
    for i, record in enumerate(batch):
        scores = score_documents(fresh[i], docs)
        scores[len(previous)+i] = 0
        matches = []
        for j in scores.argsort(kind="stable")[::-1]:
            if scores[j] <= 0 or len(matches) == 4:
                break
            matches.append({"event":int(j)+1} if j < len(previous)
                           else {"record":batch[j-len(previous)]["id"]})
        if matches:
            hints.append({"record":record["id"], "compare":matches})
    return hints

def update(call, previous, batch):
    """One construction request, including the complete previous table after batch one."""
    payload = {"records":batch}
    hints = relation_hints(previous,batch)
    if hints:
        payload["relation_hints"] = hints
    if previous:
        payload["events"] = previous
    delta = call("events", payload)["events"]
    rows = {r["event"]["id"]:deepcopy(r) for r in previous}
    allowed = {r["id"] for r in batch} | {s for row in previous for s in row["sources"]}
    seen = set()
    for row in delta:
        assert_row(row)
        i = row["event"]["id"]
        if i in seen or not set(row["sources"]) <= allowed:
            raise ValueError("duplicate event or unknown source")
        seen.add(i)
        if i in rows and not set(rows[i]["sources"]) <= set(row["sources"]):
            raise ValueError("update removed provenance")
        rows[i] = row
    if sorted(rows) != list(range(1,len(rows)+1)):
        raise ValueError("event IDs must be consecutive from 1")
    if not allowed <= {s for row in rows.values() for s in row["sources"]}:
        raise ValueError("input history missing from ledger")
    for i,row in rows.items():
        for key, links in row["related"].items():
            for j in links:
                if j == i or j not in rows:
                    raise ValueError("invalid edge")
                back = rows[j]["related"][key]
                if i not in back:
                    back.append(i)
    for row in rows.values():
        if set(row["related"]["support"]) & set(row["related"]["conflict"]):
            raise ValueError("ambiguous edge")
    return [rows[i] for i in sorted(rows)]

def assert_row(row):
    if set(row) != {"event","time","situation","action","related","sources"}:
        raise ValueError("expected six event fields")
    if set(row["event"]) != {"id","type"} or type(row["event"]["id"]) is not int:
        raise ValueError("invalid event identity")
    if not isinstance(row["time"],str) or not all(isinstance(x,str) and x.strip() for x in [row["event"]["type"],row["situation"],row["action"]]):
        raise ValueError("invalid event content")
    if not isinstance(row["sources"],list) or not row["sources"] or not all(isinstance(x,str) for x in row["sources"]):
        raise ValueError("invalid provenance")
    if set(row["related"]) != {"support","conflict"} or not all(isinstance(v,list) and all(type(i) is int for i in v) for v in row["related"].values()):
        raise ValueError("invalid event links")
