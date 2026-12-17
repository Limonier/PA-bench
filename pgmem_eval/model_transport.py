"""Tailscale-only pooled HTTPS, SSE deadlines, shared circuit and retry alerts."""
import ctypes,http.client,ipaddress,json,random,socket,ssl,subprocess,threading,time
from pathlib import Path
from urllib.parse import urlsplit
from runtime_io import write_json

ROOT=Path(__file__).resolve().parent
LOCK=threading.Lock()
POOL={}
ROUTES={}
SOURCE=None
FAILURES=0
UNTIL=0
PROBE=False

def alert(context,attempt,error):
    row=dict(context=context,attempt=attempt,error_type=type(error).__name__,updated=time.time())
    path=ROOT/'runs/qwen38-nex26-20261201/alerts.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with LOCK:
        with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    message=f'PGMem 请求连续失败 {attempt} 次，当前图保留并继续重试。\n{context}\n异常类型：{type(error).__name__}\n详情见 pgmem_eval/runs 下的 alerts.jsonl。'
    def show():
        import importlib.util
        spec=importlib.util.spec_from_file_location('existing_guardian',ROOT.parent/'mega_stratified150/watchdog.py')
        guardian=importlib.util.module_from_spec(spec);spec.loader.exec_module(guardian)
        guardian.notice(message)
    threading.Thread(target=show,daemon=True).start()

def permit():
    global PROBE
    while True:
        with LOCK:
            if FAILURES<3:return
            if time.monotonic()>=UNTIL and not PROBE:
                PROBE=True;return
        time.sleep(.2)

def circuit(ok):
    global FAILURES,UNTIL,PROBE
    with LOCK:
        if ok:FAILURES=0;UNTIL=0
        else:FAILURES+=1;UNTIL=time.monotonic()+min(60,10*FAILURES)
        PROBE=False

def route(host):
    global SOURCE
    with LOCK:
        cached=ROUTES.get(host)
        if cached and time.monotonic()-cached[0]<30:return cached[1]
    source=subprocess.check_output(['tailscale','ip','-6'],text=True,encoding='utf8',timeout=10).strip().splitlines()[0]
    resolved=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
    addresses=[a for a in resolved if ipaddress.ip_address(a[4][0]) in ipaddress.ip_network('fd7a:115c:a1e0::/48')]
    if not addresses:raise OSError('Model DNS has no Tailscale address; refusing other routes')
    target=addresses[0][4][0]
    command=f"$r = @(Find-NetRoute -RemoteIPAddress '{target}'); if ($r.Count -eq 0 -or @($r | Where-Object {{$_.InterfaceAlias -ne 'Tailscale'}}).Count -gt 0) {{exit 2}}"
    subprocess.run(['powershell.exe','-NoProfile','-Command',command],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW)
    with LOCK:SOURCE=source;ROUTES[host]=(time.monotonic(),addresses)
    write_json(ROOT/'runs/qwen38-nex26-20261201/network-route.json',dict(policy='tailscale_only',interface='Tailscale',verified=time.time(),host=host))
    return addresses

class Connection(http.client.HTTPSConnection):
    def connect(self):
        addresses=route(self.host)
        def dial(address,timeout=10,source_address=None):
            last=None
            for family,kind,proto,_,target in addresses:
                sock=socket.socket(family,kind,proto)
                try:
                    sock.settimeout(10);sock.bind((SOURCE,0,0,0));sock.connect(target);return sock
                except OSError as exc:last=exc;sock.close()
            raise last or OSError('Tailscale unavailable')
        self._create_connection=dial
        super().connect()

class HTTPFailure(OSError):
    def __init__(self,status,retry_after=0):self.status=status;self.retry_after=retry_after;super().__init__(f'HTTP {status}')

def stream(response,conn,metrics,started,first=180,idle=60,total=600):
    state={'last':None};stop=threading.Event()
    def watch():
        while not stop.wait(.1):
            now=time.monotonic();last=state['last']
            kind='total' if now-started>total else 'first_content' if last is None and now-started>first else 'content_idle' if last is not None and now-last>idle else None
            if kind:
                metrics['timeout_kind']=kind
                try:conn.sock.shutdown(socket.SHUT_RDWR)
                except (OSError,AttributeError):pass
                return
    threading.Thread(target=watch,daemon=True).start()
    content='';reasoning='';usage={};finish=None;done=False
    try:
        for line in response:
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':done=True;continue
            if not raw:continue
            metrics.setdefault('first_event_seconds',time.monotonic()-started)
            event=json.loads(raw)
            if event.get('error'):raise OSError('Upstream stream error')
            if event.get('usage'):usage=event['usage']
            for choice in event.get('choices',[]):
                delta=choice.get('delta',{})
                for field,key in [('content','first_answer_seconds'),('reasoning_content','first_reasoning_seconds')]:
                    if delta.get(field):metrics.setdefault(key,time.monotonic()-started);state['last']=time.monotonic()
                content+=delta.get('content') or '';reasoning+=delta.get('reasoning_content') or ''
                finish=choice.get('finish_reason') or finish
        if metrics.get('timeout_kind'):raise TimeoutError(metrics['timeout_kind'])
        if not done or not finish:raise OSError('Incomplete SSE response')
        return dict(choices=[dict(message=dict(content=content,reasoning_content=reasoning),finish_reason=finish)],usage=usage)
    finally:stop.set()

def request(endpoint,key,body,metrics):
    url=urlsplit(endpoint);started=time.monotonic();metrics.update(connection_reused=False,route='tailscale_only')
    with LOCK:pool=POOL.setdefault(url.hostname,[]);item=pool.pop() if pool else None
    if item and time.monotonic()-item[1]<30:conn=item[0];metrics['connection_reused']=True
    else:
        if item:item[0].close()
        conn=Connection(url.hostname,timeout=10,context=ssl.create_default_context())
    try:
        if not metrics['connection_reused']:conn.connect()
        metrics['connect_seconds']=time.monotonic()-started
        conn.sock.settimeout(180)
        conn.request('POST',url.path+'/chat/completions',json.dumps(body).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json','Connection':'keep-alive'})
        response=conn.getresponse();metrics.update(http_status=response.status,headers_seconds=time.monotonic()-started)
        if response.status!=200:
            delay=response.getheader('Retry-After','0')
            raise HTTPFailure(response.status,float(delay) if delay.isdigit() else 0)
        result=stream(response,conn,metrics,started)
        metrics['seconds']=time.monotonic()-started
        if not response.will_close and conn.sock is not None:
            with LOCK:POOL[url.hostname].append((conn,time.monotonic()))
        else:conn.close()
        return result
    except Exception:
        conn.close();metrics['seconds']=time.monotonic()-started;raise

def backoff(attempt,error):return max(min(60,2**min(attempt,5))+random.uniform(0,1),getattr(error,'retry_after',0))
