def answer(call, question, traits, evidence):
    value = call("answer", {"question":question,"profile":traits,"evidence":evidence})["answer"]
    options = question.get("options")
    if options:
        if type(value) is not int or not 0 <= value < len(options):
            raise ValueError("invalid predicted option")
    elif not isinstance(value,str):
        raise ValueError("expected text")
    return value

def score(question,pred,gold):
    opts = question.get("options")
    if opts and (type(gold) is not int or not 0 <= gold < len(opts)):
        raise ValueError("invalid gold index")
    if question.get("metric") == "ordinal":
        if not opts or len(opts)<2:
            raise ValueError("ordinal requires two or more ordered options")
        return 1-abs(pred-gold)/(len(opts)-1)
    if question.get("metric","exact") != "exact":
        raise ValueError("unsupported metric: add benchmark scorer before training")
    return float(pred==gold)
