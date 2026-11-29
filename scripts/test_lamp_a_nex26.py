"""Offline request contract and six-task GPG smoke; no live requests."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import run_lamp_a_nex26 as runner
import timed_nex

requests = []
class Connection:
    def __init__(self, *args, **kwargs):
        self.sock = None
    def connect(self):
        self.sock = object()
    def request(self, method, path, data, headers):
        requests.append(json.loads(data))
    def getresponse(self):
        self.status = 200
        self.events = iter([
            b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n',
            b'data: {"usage":{"prompt_tokens":2,"completion_tokens":1}}\n',
            b'data: [DONE]\n'])
        return self
    def readline(self):
        return next(self.events, b'')
    def close(self):
        pass

with patch.dict(os.environ, {'PA_BENCH_ALT_MODEL': runner.MODEL,
    'PA_BENCH_ALT_KEY': 'synthetic-test-only', 'PA_BENCH_REUSE_HTTPS': '0'}), \
    patch.object(timed_nex.http.client, 'HTTPSConnection', Connection):
    assert runner.generate([{'role': 'user', 'content': 'Synthetic prompt'}])['status'] == 'complete'
assert len(requests) == 1
body = requests[0]
assert body['model'] == runner.MODEL
assert body['chat_template_kwargs'] == {'enable_thinking': False}
assert body['temperature'] == 0
assert not set(body) & {'max_tokens', 'max_completion_tokens', 'thinking_budget'}

class Tokenizer:
    def __call__(self, text, **kwargs):
        assert kwargs['truncation'] is False and 'max_length' not in kwargs
        return {'input_ids': list(range(len(text)))}
    def batch_decode(self, *args, **kwargs):
        return ['synthetic']
runner.UncappedTokenizer(Tokenizer())('x' * 2000, max_length=8, truncation=True)

with tempfile.TemporaryDirectory() as folder:
    for task, rows in runner.cohort():
        question, gold = rows[0]
        outputs = iter(['synthetic digest', 'unclipped profile ' * 300, str(gold)])
        calls = []
        def request(messages):
            calls.append(messages)
            return dict(status='complete', answer=next(outputs), seconds=0, usage={
                'prompt_tokens': 1, 'completion_tokens': 1}, finish_reason='stop')
        row = runner.predict(task, question, gold, Path(folder), request=request)
        assert row['status'] == 'complete', row.get('error_type')
        assert len(calls) == 3
        assert row['generated_profile'].strip() in row['prompt']
        assert row['history_count'] == min(4, len(question['profile']))
        assert row['reference_input_tokens'] > 512
print('PASS: Nex2.6 request disables thinking, omits token caps; all six GPG task pipelines preserve long profiles')
