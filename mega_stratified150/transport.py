"""Nex 2.6 streaming, with a watchdog for first-token and inter-token silence."""
import http.client
import json
import os
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

MODEL = 'Nex-N2.6-W8A8'
URL = 'https://8bjahbmodog5ce5kj99k8koqm9hcg9kc.openapi-sj.sii.edu.cn/v1'
QWEN = 'Qwen3.8-27B'
QWEN_URL = 'https://cqhbod8bjjjbcoakk8pmeebgkaq9akcq.openapi-sj.sii.edu.cn/v1'
IDLE_SECONDS = int(os.getenv('MEGA150_IDLE_SECONDS','60'))
HEARTBEAT = os.getenv('MEGA150_HEARTBEAT')
_heartbeat_lock=threading.Lock()
_last_heartbeat=0.0

def token_heartbeat(model):
    """At most one write each second across concurrent requests; no text/keys."""
    global _last_heartbeat
    if not HEARTBEAT:return
    now=time.monotonic()
    with _heartbeat_lock:
        if now-_last_heartbeat<1:return
        path=Path(HEARTBEAT)
        temp=path.with_suffix('.tmp')
        try:
            temp.write_text(json.dumps(dict(timestamp=time.time(),model=model)),encoding='utf8')
            temp.replace(path)
            _last_heartbeat=now
        except OSError:
            # A transient monitor-file lock must never fail a model request.
            pass

def ask(prompt, effort, model=MODEL, messages=None):
    endpoint = urlsplit(QWEN_URL if model==QWEN else URL)
    conn = http.client.HTTPSConnection(endpoint.hostname, timeout=IDLE_SECONDS)
    stopped = threading.Event()
    timed_out = threading.Event()
    last = time.monotonic()
    start=last
    timing={'stage':'connect'}
    sock = None
    def watch():
        while not stopped.wait(.2):
            if time.monotonic()-last >= IDLE_SECONDS:
                timed_out.set()
                if sock:
                    try:sock.shutdown(socket.SHUT_RDWR)
                    except OSError:pass
                return
    watcher = threading.Thread(target=watch,daemon=True)
    watcher.start()
    text = []
    reason = []
    usage = None
    done = False
    finish = None
    try:
        conn.connect()
        sock = conn.sock
        timing['connect_seconds']=time.monotonic()-start
        if timed_out.is_set():raise TimeoutError(f'no token for {IDLE_SECONDS} seconds')
        body = dict(model=model, messages=messages if messages is not None else [dict(role='user',content=prompt)], temperature=0,
                    stream=True, stream_options={'include_usage':True},
                    chat_template_kwargs={'enable_thinking':effort=='medium'})
        if effort=='medium':body['reasoning_effort']='medium'
        timing['stage']='submit'
        conn.request('POST',endpoint.path+'/chat/completions',json.dumps(body).encode(),
                     {'Authorization':'Bearer '+os.environ['MEGA150_QWEN_KEY' if model==QWEN else 'MEGA150_KEY'],'Content-Type':'application/json'})
        timing.update(stage='headers',submitted_seconds=time.monotonic()-start)
        response=conn.getresponse()
        timing.update(stage='stream',http_status=response.status,headers_seconds=time.monotonic()-start)
        if response.status!=200:raise RuntimeError(f'HTTP {response.status}')
        for line in response:
            if timed_out.is_set():raise TimeoutError(f'no token for {IDLE_SECONDS} seconds')
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':done=True;break
            if not data:continue
            event=json.loads(data)
            if event.get('error'):raise RuntimeError('upstream stream error')
            if event.get('usage'):usage=event['usage']
            for choice in event.get('choices',[]):
                delta=choice.get('delta',{})
                for field,dest in [('content',text),('reasoning_content',reason)]:
                    if delta.get(field):
                        dest.append(delta[field])
                        last=time.monotonic()
                        token_heartbeat(model)
                        timing.setdefault('first_token_seconds',last-start)
                        timing['last_token_seconds']=last-start
                finish=choice.get('finish_reason') or finish
        if timed_out.is_set():raise TimeoutError(f'no token for {IDLE_SECONDS} seconds')
        if not done or not text or finish!='stop':raise RuntimeError(f'incomplete stream: {finish}')
        return dict(answer=''.join(text),reasoning_chars=sum(map(len,reason)),usage=usage,timing=timing)
    except Exception as exc:
        if timed_out.is_set() or isinstance(exc,TimeoutError):
            exc=TimeoutError(f'no token for {IDLE_SECONDS} seconds')
            timing['timeout_kind']='inter_token' if 'first_token_seconds' in timing else 'first_token'
            exc.timing=timing
            raise exc from None
        exc.timing=timing
        raise
    finally:
        stopped.set()
        conn.close()

