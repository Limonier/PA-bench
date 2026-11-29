"""Offline guard: duplicate events and stateful retries must remain separate."""
from preparation import ExtractionReplay
import sys
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory


def test_replay():
    messages=[{'role':'user','content':'same event'}]
    requests=[(0,messages),(1,messages)]
    fallback=[]
    replay=ExtractionReplay(requests,lambda _: 'extracted',
        lambda *a,**kw: fallback.append(a) or 'live',workers=2)
    replay.scope=0
    assert replay(messages)=='extracted'
    assert replay(messages)=='live'  # Retry must not consume event 1's response.
    replay.scope=1
    assert replay(messages)=='extracted'
    assert replay(messages,temperature=.3)=='live'
    assert replay.hits==2 and not replay.ready and len(fallback)==2


def test_memory_only_input():
    from answer_inputs import prompt_for, evidence_slot
    memory='NATIVE_MEMORY '*1000+'END_OF_COMPLETE_ARTIFACT'
    fake=SimpleNamespace(
        finger_template=lambda: lambda *args: '\n\n## Input\n'+'\n'.join(args),
        screenshot_prompt=lambda text,n: text,
        nex_tokenizer=lambda: SimpleNamespace(encode=lambda text,**kw: SimpleNamespace(ids=list(text))),
        CONCISE_REASONING_NOTE='brief')
    case={'profile':'profile','time':'time','scenario':'scenario','history':[SimpleNamespace(text='RAW_HISTORY_IS_PRESENT')]}
    with patch.dict(sys.modules,{'run_memory_pairing':fake}):
        for method in ('mem0','omem'):
            text,meta=prompt_for('fingertip',case,method,memory)
            assert 'END_OF_COMPLETE_ARTIFACT' in text
            assert 'RAW_HISTORY_IS_PRESENT' in text
            assert meta['memory_tokens_reference']>512 and meta['memory_artifact_token_cap'] is None
            assert meta['raw_history_attached']
            assert meta['additional_prompt_tokens_reference']>0
            empty,_=prompt_for('fingertip',case,method,'')
            assert 'RAW_HISTORY_IS_PRESENT' in empty
    try:evidence_slot('pgmem',memory)
    except ValueError:pass
    else:raise AssertionError('PGMem must not enter this evaluation')


def test_extraction_checkpoint():
    messages=[{'role':'user','content':'same'}]
    calls=[]
    with TemporaryDirectory() as cache:
        def extract(_):
            calls.append(1)
            return 'frozen extraction'
        for _ in range(2):
            replay=ExtractionReplay([(0,messages),(1,messages)],extract,lambda *_:'live',
                workers=1,cache_dir=cache)
            replay.scope=0
            assert replay(messages)=='frozen extraction'
        assert len(calls)==2  # Resume reused both independent event checkpoints.


if __name__=='__main__':
    test_replay()
    test_memory_only_input()
    test_extraction_checkpoint()
    print('Passed: extraction replay, stateful fallback, full artifact, no raw-history fallback, PGMem exclusion')
