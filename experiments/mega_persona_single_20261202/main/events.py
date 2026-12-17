from copy import deepcopy

def update(call, previous, batch):
    """One construction request, including the complete previous table after batch one."""
    payload = {"records":batch}
    if previous:
        payload["events"] = previous
    delta = call("events", payload)["events"]
    rows = {r["event"]["id"]:deepcopy(r) for r in previous}
    allowed = {r["id"] for r in batch} | {s for row in previous for s in row["sources"]}
    seen = set()
    for row in delta:
        assert_row(row)
        i = row["event"]["id"]
        if i in seen:
            prior = rows[i]
            if any(prior[k] != row[k] for k in row if k != "related"):
                raise ValueError("conflicting duplicate event")
            for k in ("support","conflict"):
                row["related"][k] = sorted(set(row["related"][k]) | set(prior["related"][k]))
        if not set(row["sources"]) <= allowed:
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
