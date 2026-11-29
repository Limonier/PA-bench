"""Offline: official boundaries, common prompts, usage accounting and replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import run


def main():
    manifest=json.loads((run.OUT/'manifest.json').read_text(encoding='utf8'))
    assert len(manifest['cases'])==6
    for size in ['32k','128k','opposed']:
        cases=[r for r in manifest['cases'] if r['size']==size]
        assert len(cases)==2 and len({r['history_id'] for r in cases})==2
    for item in manifest['cases']:
        case=json.loads((run.OUT/'cases'/(item['id']+'.json')).read_text(encoding='utf8'))
        if case['bench']=='personamem':assert len(case['messages'])==case['cutoff'] and case['gold'] in 'abcd'
    import timed_nex
    schema=dict(type='object',properties=dict(answer=dict(type='string')),required=['answer'],additionalProperties=False)
    response=dict(status='complete',seconds=.01,answer='{"answer":"a"}',usage=dict(prompt_tokens=12,completion_tokens=4))
    with TemporaryDirectory() as tmp:
        client=run.Client(Path(tmp));client.stage='build'
        with patch.object(timed_nex,'phase',return_value=response) as api:
            assert client.generate('official prompt',guided_json=schema)['_usage']['prompt_tokens']==12
            other=run.Client(Path(tmp));other.stage='build'
            assert other.generate('official prompt',guided_json=schema)['answer']=='a' and api.call_count==1
        calls=[json.loads(s) for s in (Path(tmp)/'calls.jsonl').read_text().splitlines()]
        assert len(calls)==1 and calls[0]['usage']['completion_tokens']==4
        with patch.object(timed_nex,'phase',return_value=dict(response,answer='not json')) as api:
            try:client.generate('malformed',guided_json=schema)
            except run.StopCase:pass
            else:raise AssertionError('Invalid model output silently accepted')
            assert api.call_count==3 and client.failure is not None
    with TemporaryDirectory() as tmp:
        client=run.Client(Path(tmp),capture=True)
        with patch.object(timed_nex,'phase') as api:
            try:client.generate('capture pending',guided_json=schema)
            except run.CapturePending:pass
            else:raise AssertionError('Capture submitted or silently continued')
            assert client.failure is not None and not api.called
            try:client.generate('must remain stopped',guided_json=schema)
            except run.CapturePending:pass
            else:raise AssertionError('Native exception swallowing resumed capture')
    print('Cost-pilot checks passed: six distinct-history cases, cutoffs, validated cache replay and real-call accounting')


if __name__=='__main__':main()
