"""Offline regression for transient Windows locks and orphan recovery."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from pilot300 import write, latest
from watch300 import action

with tempfile.TemporaryDirectory() as folder:
    path=Path(folder)/'status.json'
    original=Path.replace
    calls=[]
    def transient(self,target):
        calls.append(1)
        if len(calls)<3:raise PermissionError('simulated reader lock')
        return original(self,target)
    with patch.object(Path,'replace',transient):
        assert write(path,{'valid':181})
    assert json.loads(path.read_text())=={'valid':181} and len(calls)==3
    with patch.object(Path,'replace',side_effect=PermissionError('persistent reader lock')):
        assert write(path,{'valid':182}) is False
    assert json.loads(path.read_text())=={'valid':181}
    assert not list(Path(folder).glob('*.tmp'))
    path.write_text('{"id":"ok","status":"complete"}\n{"id":')
    assert latest(path)=={'ok':{'id':'ok','status':'complete'}}
assert action(True,True,'generating')=='monitoring'
assert action(False,True,'generating')=='recover_orphan'
assert action(False,False,'needs_attention')=='restart'
assert action(False,False,'complete')=='finished'
print('Recovery regression passed; no model calls or experiment processes touched.')
