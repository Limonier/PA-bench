"""Replay exact first-batch prompts that timed out with Nex, using Qwen."""
import getpass
import hashlib
import http.client
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlsplit
from memory import mem0,omem,read_json,parse_entries,batches

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/qwen-timeout-probe'
URL='https://cqhbod8bjjjbcoakk8pmeebgkaq9akcq.openapi-sj.sii.edu.cn/v1'

class Captured(Exception):
    pass

def cases():
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    calls=[json.loads(l) for l in (HERE/'results/calls.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    out=[]
    for method,fn in [('mem0',mem0),('omem',omem)]:
        seen=set()
        for r in calls:
            if r['method']!=method or r['stage']!='construct' or r.get('error')!='TimeoutError' or r['user'] in seen:continue
            history=data['histories'][r['user']]
            def capture(prompt):raise Captured(prompt)
            try:fn(history,capture)
            except Captured as e:prompt=e.args[0]
            if hashlib.sha256(prompt.encode()).hexdigest()!=r['prompt_sha256']:continue
            seen.add(r['user'])
            out.append(dict(user=r['user'],method=method,prompt=prompt,prompt_sha256=r['prompt_sha256'],nex_seconds=r['seconds'],sources=[h['id'] for h in next(iter(batches(history)))]))
            if len(seen)==5:break
    return out

def probe(case, max_tokens=None):
    endpoint=urlsplit(URL)
    conn=http.client.HTTPSConnection(endpoint.hostname,timeout=60)
    start=time.monotonic();last=start
    stop=threading.Event(); expired=threading.Event();sock=None
    result={k:v for k,v in case.items() if k not in ('prompt','sources')}
    result.update(model='Qwen3.8-27B',effort='none',prompt_chars=len(case['prompt']),stage='connect',status='running')
    def watch():
        while not stop.wait(.2):
            if time.monotonic()-last>=60:
                expired.set()
                if sock:
                    try:sock.shutdown(socket.SHUT_RDWR)
                    except OSError:pass
                break
    watchdog=threading.Thread(target=watch,daemon=True);watchdog.start()
    content=[];reason=[];done=False;finish=None
    def elapsed():return time.monotonic()-start
    try:
        conn.connect();sock=conn.sock;result['connect_seconds']=elapsed()
        if expired.is_set():raise TimeoutError()
        result['stage']='submit'
        body=dict(model='Qwen3.8-27B',messages=[dict(role='user',content=case['prompt'])],temperature=0,stream=True,stream_options={'include_usage':True},chat_template_kwargs={'enable_thinking':False})
        if max_tokens is not None:body['max_tokens']=max_tokens
        conn.request('POST',endpoint.path+'/chat/completions',json.dumps(body).encode(),{'Authorization':'Bearer '+os.environ['QWEN_PROBE_KEY'],'Content-Type':'application/json'})
        result['submitted_seconds']=elapsed();result['stage']='headers'
        response=conn.getresponse();result.update(http_status=response.status,headers_seconds=elapsed(),stage='stream')
        if response.status!=200:raise RuntimeError('HTTP '+str(response.status))
        for line in response:
            if expired.is_set():raise TimeoutError()
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if not data:continue
            if data==b'[DONE]':done=True;break
            result.setdefault('first_event_seconds',elapsed())
            e=json.loads(data)
            if e.get('error'):raise RuntimeError('upstream error')
            if e.get('usage'):result['usage']=e['usage']
            for c in e.get('choices',[]):
                for field,target in [('content',content),('reasoning_content',reason)]:
                    s=c.get('delta',{}).get(field)
                    if s:
                        target.append(s);last=time.monotonic()
                        result.setdefault('first_token_seconds',elapsed())
                        result.setdefault('first_'+field+'_seconds',elapsed())
                        result['last_token_seconds']=elapsed()
                finish=c.get('finish_reason') or finish
        if expired.is_set():raise TimeoutError()
        if not done or not content or (finish!='stop' and not (max_tokens is not None and finish=='length')):raise RuntimeError('incomplete stream')
        result['status']='complete';result['stage']='validation'
        allowed=set(case['sources']);response=''.join(content)
        result['response']=response
        try:
            if max_tokens is not None:
                result['schema_valid']=None
            elif case['method']=='mem0':parse_entries(response,allowed)
            else:
                v=read_json(response)
                parse_entries(json.dumps(v['attributes']),allowed)
                parse_entries(json.dumps(v['episodes']),allowed)
            if max_tokens is None:result['schema_valid']=True
        except Exception as e:
            result.update(schema_valid=False,schema_error=type(e).__name__)
    except Exception as e:
        result.update(status='failed',error='TimeoutError' if expired.is_set() or isinstance(e,TimeoutError) else type(e).__name__)
        if result['error']=='TimeoutError':result['timeout_kind']='inter_token' if 'first_token_seconds' in result else 'first_token'
    finally:
        stop.set();conn.close()
        result.update(seconds=elapsed(),content_chars=sum(map(len,content)),reasoning_chars=sum(map(len,reason)),done_received=done,finish_reason=finish)
        target=OUT/(case.get('probe_id',case['method']+'-'+case['user'])+'.json')
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(case['method'],case['user'],result['status'],result.get('first_token_seconds'),result.get('http_status'),flush=True)
    return result

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    selected=cases()
    print('Exact matching timeout prompts:',len(selected),flush=True)
    assert len(selected)>=5
    os.environ['QWEN_PROBE_KEY']=getpass.getpass('Qwen credential (hidden): ')
    results=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(probe,c) for c in selected]
        for f in as_completed(futures):results.append(f.result())
    (OUT/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
