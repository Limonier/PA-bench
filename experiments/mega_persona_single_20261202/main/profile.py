def profile_input(events, records, old):
    return {"events":events,"history":records,"previous_profile":old}

def build(call, data, temperature=0):
    result = call("profile", data, temperature=temperature)
    claims = result["claims"]
    traits = [c["trait"] for c in claims]
    audit = [{k:c[k] for k in ("support","counterexamples")} for c in claims]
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
