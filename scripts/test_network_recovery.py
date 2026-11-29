"""Offline recovery checks: no network, credentials, or model weights."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch

import network_recovery as recovery
import timed_nex


class Socket:
    def __init__(self): self.closed = threading.Event()
    def shutdown(self, *_): self.closed.set()
    def close(self): self.closed.set()
    def settimeout(self, *_): pass


class Heartbeats:
    def __init__(self, *_, **__): self.sock = Socket()
    def connect(self): pass
    def request(self, *_): pass
    def getresponse(self): self.status = 200; return self
    def getheader(self, _): return None
    def readline(self):
        self.sock.closed.wait(.002)
        return b'' if self.sock.closed.is_set() else b'data: {"choices": []}\n'
    def close(self): self.sock.close()


def main():
    policy = dict(recovery.POLICY, first_content_seconds=.08,
                  idle_content_seconds=.08, total_seconds=.5)
    with patch.object(timed_nex.http.client, 'HTTPSConnection', Heartbeats), patch.object(timed_nex, 'load_key', return_value='test'):
        start = time.monotonic()
        row = timed_nex._phase('test', 'none', None, network_policy=policy)
        assert row['status'] == 'deadline' and row['timeout_kind'] == 'first_content', row
        assert row['answer_chars'] == 0 and time.monotonic() - start < .4

    class StalledContent(Heartbeats):
        def getresponse(self): self.first = True; return super().getresponse()
        def readline(self):
            if self.first:
                self.first = False
                return b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
            return super().readline()
    with patch.object(timed_nex.http.client, 'HTTPSConnection', StalledContent), patch.object(timed_nex, 'load_key', return_value='test'):
        row = timed_nex._phase('test', 'none', None, network_policy=policy)
        assert row['status'] == 'deadline' and row['timeout_kind'] == 'content_idle'
        assert row['answer'] == 'partial'

    with patch.dict(os.environ, PA_BENCH_RESILIENT='1'), patch.object(timed_nex, '_phase', side_effect=[
        dict(status='ConnectionResetError', seconds=.01),
        dict(status='complete', seconds=.01, answer='ok'),
    ]) as call, patch.object(timed_nex.time, 'sleep'):
        row = timed_nex.phase('identical', 'none', None)
        assert call.call_count == 2 and len(row['transport_attempts']) == 2
        assert all(c.args[:2] == ('identical', 'none') for c in call.call_args_list)
    for bad in [dict(status='RuntimeError', http_status=403),
                dict(status='incomplete', finish_reason='length')]:
        assert not recovery.transient(bad)
    with patch.dict(os.environ, PA_BENCH_RESILIENT='1'), patch.object(timed_nex, '_phase', return_value={
        'status':'RuntimeError','http_status':429,'retry_after_seconds':60,'seconds':.01}) as api, patch.object(timed_nex.time,'sleep') as sleep:
        timed_nex.phase('test','none',None)
        assert api.call_count==1 and not sleep.called

    order = []
    def execute(case):
        order.append(case['id'])
        failed = case['id'] == '001' and order.count('001') == 1
        return dict(id=case['id'], status='deadline' if failed else 'complete',
                    track_wall_seconds=.01, calls=[])
    saved = {}
    rows = list(recovery.deferred_rows([{'id': '001'}, {'id': '002'}], execute, saved, 1, cooldowns=(0, 0)))
    assert order == ['001', '002', '001'], order
    assert len(rows) == 3 and saved['001']['attempt'] == 2
    def fail(case): return dict(id=case['id'], status='deadline', calls=[])
    rows = list(recovery.deferred_rows([{'id': '001'}], fail, {}, 1, cooldowns=(0, 0)))
    assert len(rows) == 3 and rows[-1]['recovery_state'] == 'exhausted'
    tries=0
    def eventually(case):
        nonlocal tries
        tries+=1
        return dict(id=case['id'],status='complete' if tries==6 else 'deadline',calls=[])
    rows=list(recovery.deferred_rows([{'id':'eventual'}],eventually,{},1,
              cooldowns=(0,0),max_attempts=None,max_active_seconds=None))
    assert len(rows)==6 and rows[-1]['status']=='complete'
    lock=threading.Lock()
    active=0
    peak=0
    def concurrent(case):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        time.sleep(.01)
        with lock:active-=1
        return dict(id=case['id'],status='complete',calls=[])
    rows=list(recovery.deferred_rows([{'id':str(i)} for i in range(8)],concurrent,{},3,cooldowns=(0,0)))
    assert len(rows)==8 and 1<peak<=3
    peak=0
    old={str(i):{'attempt':3,'retry_not_before_unix':time.time()-1} for i in range(8)}
    rows=list(recovery.deferred_rows([{'id':str(i)} for i in range(8)],concurrent,old,3,
        cooldowns=(0,0),max_attempts=None,max_active_seconds=None))
    assert len(rows)==8 and 1<peak<=3 and all(r['attempt']==4 for r in rows)

    import run_memory_pairing as pairing
    def request(*args, **kwargs):
        return {'choices': [{'message': {'content': 'cached planner output'}}], 'usage': {}}
    with TemporaryDirectory() as tmp:
        for attempt in range(2):
            model = pairing.TaskModel(request=request)
            model.stage = 'memory_write'
            model.preparation_checkpoint = Path(tmp)/'cache'
            with patch.object(model, 'request', wraps=request) as api:
                assert model([{'role': 'user', 'content': 'event'}]) == 'cached planner output'
                assert api.call_count == (1 if attempt == 0 else 0)
        case = dict(id='test:001', user_id='test', history_ids=[], row_index=0, legacy_id='test')
        previous = dict(failure_stage='answer', prompt='EXACT ORIGINAL PROMPT', retrieved_memory='saved', attempt=1)
        with patch.object(pairing, 'prompt_for', side_effect=AssertionError('must reuse prompt')):
            row = pairing.predict('fingertip','omem',case,Path(tmp),request=request,
                make_backend=lambda *a: (_ for _ in ()).throw(AssertionError('must not rebuild')),
                answer_limit=None,answer_effort='none',resume_item=previous)
        assert row['status']=='complete' and row['preparation_reused'] and len(row['calls'])==1, row
    print('Recovery checks passed: heartbeat timeout, stalled content, retry classification, deferred order/limits, planner replay, answer reuse')


if __name__ == '__main__': main()
