"""Offline attribution: distinguish observations, recovery, timing anomalies and data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from failure_report import build_report


def main():
    with TemporaryDirectory() as tmp:
        base=Path(tmp);folder=base/'omem';folder.mkdir()
        timeout=dict(status='deadline',stage='answer',seconds=30,diagnostic=dict(category='client_deadline',
            evidence=dict(http_status=200,timeout_kind='first_content',seconds=30,answer_chars=0)))
        interrupted=dict(timeout,transport_attempts=[dict(timeout,status='ConnectionResetError'),timeout])
        rows=[dict(id='a',attempt=1,status='deadline',calls=[interrupted],error='Bearer SECRET_TEST_VALUE'),
              dict(id='a',attempt=2,status='complete',calls=[]),
              dict(id='b',attempt=1,status='method_error',failure_stage='memory_write',calls=[],error='RuntimeError: O-Mem event router failed after 3 attempts'),
              dict(id='c',attempt=1,status='deadline',calls=[dict(timeout,diagnostic=dict(evidence=dict(timeout_kind='first_content',seconds=36000)))]),
              dict(id='d',attempt=1,status='client_error',calls=[dict(status='client_error',stage='answer',diagnostic=dict(evidence=dict(http_status=403)))])]
        (folder/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)+'{',encoding='utf8')
        result=build_report(base,4)['methods']['omem']
        assert result['complete']==1 and result['failure_events']==5 and result['long_elapsed_events']==1
        assert result['failure_categories']['memory_router_output']==1 and result['failure_categories']['authentication']==1
        events=[json.loads(s) for s in (folder/'failure-events.jsonl').read_text(encoding='utf8').splitlines()]
        assert len([e for e in events if e['id']=='a'])==2
        assert all(e['eventually_recovered'] for e in events if e['id']=='a')
        assert result['invalid_or_partial_lines']==1
        assert 'SECRET_TEST_VALUE' not in ''.join(p.read_text(encoding='utf8') for p in base.rglob('*') if p.is_file() and p.name!='predictions.jsonl')
    print('Failure report checks passed: wire retries, format errors, auth, suspension anomaly, recovery and no raw data export')


if __name__=='__main__':main()
