"""Resume pre-question cutoffs and cache successful responses before validation."""
import getpass,os,sys,json,re,hashlib
from pathlib import Path
from run import read,save,simulate
from main import events,profile
from main.client import Client
from main.attention import Policy
p=Path(__file__).resolve().parent
out=p/"runs/u1448-full-v2"
d=read(p/"input.json")
for key in ("SII_NEX_KEY","SII_QWEN_KEY"): os.environ[key]=getpass.getpass(key+": ")
client=Client()
history=[]
ledger=[]
portrait={"traits":[],"audit":[]}
calls=read(out/"calls.json")
try:
    for i,b in enumerate(d["batches"][:-2],1):
        dest=out/f"batch-{i:04}.json"
        if dest.exists():
            state=read(dest)["state"]
            history,ledger,portrait=state["history"],state["events"],state["profile"]
            continue
        if i in (2,8,12,16):
            raw=(p/"runs/raw-responses"/(sys.argv[1] if i==2 else ("events-df784fb67852412b83807200fd3acedc.txt" if i==8 else ("events-4e34ea88879845ea81cefdb4de72b5a4.txt" if i==12 else "events-13f96495fc854822921756880c3c2ecd.txt")))).read_text(encoding="utf8")
            decoder=json.JSONDecoder()
            obj=decoder.raw_decode(raw[raw.index("{"):])[0]
            ledger=events.update(lambda *_:obj,ledger,b["records"])
        else:
            ledger=events.update(client,ledger,b["records"])
        history=history+b["records"]
        profile_call=client
        if i==8:
            cached=json.loads((p/"runs/raw-responses/profile-847d175d941842b48b87992cf4572d4b.txt").read_text(encoding="utf8")+"}")
            profile_call=lambda *a,**k:cached
        portrait=profile.build(profile_call,profile.profile_input(ledger,history,portrait))
        state=dict(history=history,events=ledger,profile=portrait)
        save(dest,dict(user=d["user"],state=state,predictions=[],weights=Policy().w.tolist()))
        print("built",i,len(history),flush=True)
    import run
    # Continue the same simulate loop with the validated pre-question state.
    run.simulate(d,client,out,Policy(),train=True,budget=256,penalty=.02,lr=.03,seed=42,
                 initial=state,skip=len(d["batches"])-2)
finally:
    save(out/"calls.json",calls+client.calls)
