def profile_input(events, records, old, feedback=None):
    payload = {"events":events,"history":records,"previous_profile":old}
    if feedback is not None:
        fields = ("id","prediction","gold","score","empty_prediction","empty_score","reward")
        payload["batch_feedback"] = [{k:r[k] for k in fields if k in r} for r in feedback]
    return payload

def build(call, data, temperature=0):
    result = call("profile", data, temperature=temperature)
    traits, audit = result["traits"], result["audit"]
    ids = {e["event"]["id"] for e in data["events"]}
    if not isinstance(traits,list) or not isinstance(audit,list) or len(traits)!=len(audit):
        raise ValueError("profile audit mismatch")
    for trait, refs in zip(traits,audit):
        if not isinstance(trait,str) or not trait.strip() or not refs["support"]:
            raise ValueError("ungrounded profile claim")
        for field in ("support","counterexamples"):
            if not isinstance(refs[field],list) or not set(refs[field]) <= ids:
                raise ValueError("unknown profile evidence")
    return {"traits":traits,"audit":audit}
