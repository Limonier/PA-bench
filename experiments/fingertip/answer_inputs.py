"""Raw20 plus untruncated native memory evidence, with measured incremental size."""
import json
import os
import time
from pathlib import Path


def evidence_slot(method, memory):
    if method not in ('mem0','omem','gpg'):
        raise ValueError('This protocol evaluates Mem0, O-Mem and GPG')
    # Same outer form for both methods; do not summarize or rewrite native content.
    return json.dumps({'memory_evidence':memory or ''},ensure_ascii=False)


def prompt_for(bench, case, method, memory='', digest='', concise_reasoning=False):
    if bench != 'fingertip':
        raise ValueError('FingerTip-only protocol')
    from run_memory_pairing import finger_template, screenshot_prompt, nex_tokenizer, CONCISE_REASONING_NOTE
    evidence=evidence_slot(method,memory)
    previous=[h.text for h in case['history']]
    def build(items):
        value=screenshot_prompt(finger_template()(case['profile'],case['time'],case['scenario'],str(items)),0)
        if concise_reasoning:
            value=value.replace('\n\n## Input','\n'+CONCISE_REASONING_NOTE+'\n\n## Input',1)
        return value
    baseline=build(previous)
    text=build(previous+['补充用户记忆：'+evidence])
    tok=nex_tokenizer()
    full_tokens=len(tok.encode(text,add_special_tokens=False).ids)
    base_tokens=len(tok.encode(baseline,add_special_tokens=False).ids)
    meta={'input_tokens_nex':full_tokens,'raw20_prompt_tokens_reference':base_tokens,
        'additional_prompt_tokens_reference':full_tokens-base_tokens,
        'memory_artifact_chars':len(memory or ''),
        'memory_tokens_reference':len(tok.encode(memory or '',add_special_tokens=False).ids),
        'memory_artifact':memory or '',
        'answer_input_mode':'raw20_plus_memory','raw_history_attached':True,
        'memory_artifact_token_cap':None}
    snapshot=os.environ.get('FINGERTIP_CONTEXT_SNAPSHOT_ROOT')
    if snapshot and case.get('_measurement_started') is not None:
        folder=Path(snapshot);folder.mkdir(parents=True,exist_ok=True)
        path=folder/(case['id'].replace(':','_')+'.json')
        path.write_text(json.dumps(dict(meta,id=case['id'],method=method,
            preparation_elapsed_before_answer=time.monotonic()-case['_measurement_started'],
            snapshot_time=time.time()),ensure_ascii=False,indent=2),encoding='utf8')
    return text,meta
