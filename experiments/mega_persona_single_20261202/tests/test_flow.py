import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from main.attention import Policy
from main.events import update
from main.client import ROOT
from main.preference import candidate_pair
from run import simulate,read

class Fake:
    def __init__(self): self.calls=[]
    def __call__(self,role,data,temperature=0):
        self.calls.append((role,deepcopy(data)))
        if role=="answer": return {"answer":0}
        if role=="profile":
            return {"traits":["Usually prefers free shipping"],"audit":[{"support":[1],"counterexamples":[]}]}
        old=data.get("events",[])
        return {"events":[{"event":{"id":len(old)+i,"type":"choice"},"time":"unknown",
            "situation":"routine shipping","action":r["text"],"sources":[r["id"]],
            "related":{"support":[1] if old else [],"conflict":[]}} for i,r in enumerate(data["records"],1)]}

class Flow(unittest.TestCase):
    def test_batch_boundary_and_sources(self):
        d=read(ROOT/"examples/demo.json")
        call=Fake()
        with tempfile.TemporaryDirectory() as tmp:
            simulate(d,call,Path(tmp),Policy(),train=False,budget=100,penalty=.02,lr=.03,seed=42)
            row=read(Path(tmp)/"batch-0002.json")
        self.assertEqual([r for r,_ in call.calls],["events","profile","answer","events","profile"])
        self.assertNotIn("events",call.calls[0][1])
        self.assertEqual(len(call.calls[3][1]["events"]),1)
        self.assertNotIn("gold",str(call.calls[2][1]))
        self.assertNotIn("r2",str(call.calls[2][1]))
        self.assertEqual(row["state"]["events"][0]["related"]["support"],[2])
        self.assertEqual(row["predictions"][0]["score"],1)
        self.assertEqual(call.calls[2][1]["profile"],["Usually prefers free shipping"])
        _,pair=candidate_pair(call,row["state"],[dict(text="x",options=["y"],gold=0,evidence=[])])
        self.assertIsNone(pair)
    def test_validate_provenance(self):
        with self.assertRaises(ValueError):
            update(lambda *args:{"events":[]},[],[{"id":"r","text":"new"}])

    def test_policy_can_stop_and_train(self):
        d=read(ROOT/"examples/demo.json")
        call=Fake()
        p=Policy([-100,0,0,0,0,0,0,0])
        with tempfile.TemporaryDirectory() as tmp:
            simulate(d,call,Path(tmp),p,train=True,budget=256,penalty=.02,lr=.03,seed=3)
            item=read(Path(tmp)/"batch-0002.json")["predictions"][0]
        self.assertEqual(item["evidence"],[])
        self.assertEqual(item["reward"],0)
        self.assertEqual(item["trace"][0]["action"],"STOP")
        self.assertEqual(sum(role=="answer" for role,_ in call.calls),1)

    def test_reward_updates_weights_only_after_batch(self):
        class HelpfulEvidence(Fake):
            def __call__(self, role, data, temperature=0):
                if role=="answer":
                    return {"answer":0 if data["evidence"] else 1}
                return super().__call__(role,data,temperature)
        d=read(ROOT/"examples/demo.json")
        p=Policy([2,0,0,0,0,0,0,0])
        before=p.w.copy()
        with tempfile.TemporaryDirectory() as tmp:
            simulate(d,HelpfulEvidence(),Path(tmp),p,train=True,budget=256,penalty=.02,lr=.03,seed=42)
            item=read(Path(tmp)/"batch-0002.json")["predictions"][0]
        self.assertTrue(item["evidence"])
        self.assertGreater(item["reward"],0)
        self.assertTrue((before!=p.w).any())
