"""Prefetch only state-independent prompts; replay each response once in its event."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import hashlib
import os
from pathlib import Path


def prompt_key(messages, temperature=0):
    return json.dumps([messages, temperature], ensure_ascii=False, sort_keys=True)


class ExtractionReplay:
    def __init__(self, requests, extract, fallback, workers=10, cache_dir=None):
        def fetch(item):
            scope, messages=item
            key=json.dumps([scope,messages,os.getenv('PA_BENCH_ALT_MODEL'),'none',0,
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True,ensure_ascii=False)
            path=Path(cache_dir)/(hashlib.sha256(key.encode()).hexdigest()+'.json') if cache_dir else None
            if path and path.exists():
                try:
                    return json.loads(path.read_text(encoding='utf8'))['response']
                except (OSError,ValueError,KeyError):
                    pass  # An interrupted cache write is not a completed extraction.
            value=extract(messages)
            if path:
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps({'response':value},ensure_ascii=False),encoding='utf8')
                tmp.replace(path)
            return value
        # Do not deduplicate identical events: each receives its own model draw.
        with ThreadPoolExecutor(workers) as pool:
            responses = list(pool.map(fetch, requests))
        self.ready = {(scope, prompt_key(messages)): value
                      for (scope, messages), value in zip(requests, responses)}
        self.scope = None
        self.fallback = fallback
        self.hits = 0

    def __call__(self, messages, temperature=0, **kwargs):
        key = (self.scope, prompt_key(messages, temperature))
        if key in self.ready:
            self.hits += 1
            return self.ready.pop(key)
        # A failed extraction retry or stateful planner always executes normally.
        return self.fallback(messages, temperature=temperature, **kwargs)


def prepare(memory, method, records, model, workers=10, cache_dir=None):
    from run_memory_pairing import TaskModel
    requests = []
    if method == 'mem0':
        module = importlib.import_module(memory.memory.__class__.__module__)
        for i, r in enumerate(records):
            messages = [{'role':r.role, 'content':r.render()}]
            if r.assistant:
                messages.append({'role':'assistant', 'content':r.assistant})
            parsed = module.parse_messages(messages)
            custom = memory.memory.config.custom_fact_extraction_prompt
            system, user = (custom, f'Input:\n{parsed}') if custom else module.get_fact_retrieval_messages(parsed)
            requests.append((i, [{'role':'system','content':system}, {'role':'user','content':user}]))
    elif method == 'omem':
        module = importlib.import_module(memory.manager.__class__.__module__)
        index = memory.index
        for r in records:
            for text in [r.render()] + ([r.assistant] if r.assistant else []):
                requests.append((index, [{'role':'user','content':module.UNDERSTAND_USER_EXPERIENCE_PROMPT.format(message=text)}]))
                index += 1
    else:
        raise ValueError('Only Mem0 and O-Mem are evaluated')
    calls = []
    def fetch(messages):
        isolated = TaskModel(request=model.request, answer_limit=None, answer_effort='none')
        isolated.stage = 'memory_write'
        try:
            return isolated(messages, temperature=0)
        finally:
            calls.append(isolated.calls)
    try:
        replay = ExtractionReplay(requests, fetch, model, workers, cache_dir)
    finally:
        for trace in calls:
            for row in trace:
                row['prefetched_extraction'] = True
            model.calls.extend(trace)
    original_update = memory.update
    if method == 'mem0':
        original_chat = memory.client.chat
        original_add = memory.memory.add
        counter = 0
        def add(*args, **kwargs):
            nonlocal counter
            replay.scope = counter; counter += 1
            return original_add(*args, **kwargs)
        memory.client.chat = replay
        memory.memory.add = add
        try:
            original_update(records)
        finally:
            memory.client.chat = original_chat
            memory.memory.add = original_add
    else:
        original_chat = memory.client._chat
        original_receive = memory.manager.receive_message
        async def receive(message, index, *args, **kwargs):
            replay.scope = index
            return await original_receive(message, index, *args, **kwargs)
        memory.client._chat = replay
        memory.manager.receive_message = receive
        try:
            original_update(records)
        finally:
            memory.client._chat = original_chat
            memory.manager.receive_message = original_receive
    return {'independent_requests':len(requests), 'replayed_extractions':replay.hits,
            'unused_prefetch':len(replay.ready)}
