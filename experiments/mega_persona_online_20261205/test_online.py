import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch
import online
from run import read,save


class Fake(online.Experiment):
    def call(self,role,data,context,effort="none",temperature=0):
        if role=="answer":
            return {"answer":0 if data["evidence"] else 1}
        if role=="profile":
            return {"traits":["Usually chooses free shipping"],"audit":[{"support":[1],"counterexamples":[]}]}
        old=data.get("events",[])
        return {"events":[dict(event={"id":len(old)+i,"type":"choice"},time="",situation="shipping choice",action="free shipping",
            related={"support":[1] if old else [],"conflict":[]},sources=[r["id"]]) for i,r in enumerate(data["records"],1)]}


class Online(unittest.TestCase):
    def test_timeout_skip_persists_and_excludes_feedback(self):
        users=["a"]
        history=[dict(id=f"H{i}",text="Which shipping choice?",options=["free","paid"],answer="free") for i in range(12)]
        targets=[dict(id="final-a",user="a",question=dict(text="shipping choice?",options=["free","paid"]),gold=0)]
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"OUT",Path(tmp)),patch.object(online,"SAMPLE",3),patch.object(online,"WORKERS",2):
            root=Path(tmp)
            save(root/"dataset.json",dict(users=users,histories={"a":history},targets=targets))
            log=dict(role="answer",error="TimeoutError",context=dict(batch=2,user="a",question_id="H3"))
            (root/"calls.jsonl").write_text("\n".join(json.dumps(log) for _ in range(3))+"\n",encoding="utf8")
            Fake().run()
            self.assertEqual(read(root/"skipped.json")[0]["id"],"H3")
            self.assertFalse(any(r["id"]=="H3" for r in read(root/"training.json")["updates"]))
            cp=read(root/"a"/"batch-02.json")
            self.assertFalse(any(r["id"]=="H3" for r in cp["feedback"]))
            self.assertEqual(len(cp["state"]["history"]),6)

    def test_full_run_and_recovery(self):
        users=["a","b"]
        history=[dict(id=f"H{i}",text="Which shipping choice?",options=["free","paid"],answer="free") for i in range(12)]
        targets=[dict(id="final-"+u,user=u,question=dict(text="shipping choice?",options=["free","paid"]),gold=0) for u in users]
        with tempfile.TemporaryDirectory() as tmp,patch.object(online,"OUT",Path(tmp)),patch.object(online,"SAMPLE",3),patch.object(online,"WORKERS",2):
            save(Path(tmp)/"dataset.json",dict(users=users,histories={u:history for u in users},targets=targets))
            Fake().run()
            data=read(Path(tmp)/"training.json")
            self.assertEqual(len(data["updates"]),18)
            self.assertEqual([r["update_version"] for r in data["updates"]],list(range(1,19)))
            self.assertNotEqual(data["weights"],data["initial"])
            for u in users:
                state=read(Path(tmp)/u/"batch-04.json")
                self.assertEqual(len(state["state"]["history"]),12)
                self.assertEqual(state["stats"]["graph"]["support"]["edges"],9)
            self.assertEqual(read(Path(tmp)/"complete.json")["answers"],2)
            Fake().run()
            self.assertEqual(read(Path(tmp)/"training.json"),data)


if __name__=="__main__": unittest.main()
