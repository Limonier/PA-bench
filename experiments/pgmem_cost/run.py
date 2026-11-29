"""Native graph, loaders, chunking and prompts; Nex API replaces only inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from prepare import ROOT,SOURCE,OUT,sha,write
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
sys.path.append(str(ROOT/'digital_twin_methods/.deps'))
os.environ.update(TOKENIZERS_PARALLELISM='false',PA_BENCH_REUSE_HTTPS='1',PA_BENCH_RESILIENT='1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')


class StopCase(RuntimeError):
    terminal_task_stop=True


class CapturePending(StopCase):pass


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');write(tmp,value);tmp.replace(path)


class Client:
    def __init__(self,folder,capture=False):
        self.folder=folder;self.stage='build';self.ordinal={};self.failure=None;self.capture=capture
    def generate(self,prompt,system_prompt='',guided_json=None,temperature=0,**kw):
        from timed_nex import phase
        from network_recovery import transient, POLICY
        import jsonschema
        if self.failure:raise self.failure
        index=self.ordinal.get(self.stage,0);self.ordinal[self.stage]=index+1
        native_limit=kw.get('max_tokens');limit=None
        messages=[{'role':'system','content':system_prompt},{'role':'user','content':prompt}]
        key=hashlib.sha256(json.dumps([self.stage,index,messages,guided_json,limit,'Nex-N2.6-W8A8','none',0],sort_keys=True).encode()).hexdigest()
        cache=self.folder/'call-cache'/(key+'.json')
        if cache.exists():return json.loads(cache.read_text(encoding='utf8'))
        atomic(self.folder/'diagnostics'/'pending-request.json',dict(stage=self.stage,ordinal=index,
            prompt_sha256=key,messages=messages,schema=guided_json,native_limit=native_limit,
            input_chars=sum(len(m['content']) for m in messages),captured_unix=time.time()))
        if self.capture:
            self.failure=CapturePending('Next uncached model request captured without submission')
            raise self.failure
        attempt=0;format_failures=0
        while True:
            attempt+=1
            options=dict(messages=messages,temperature=0,max_tokens=limit)
            if guided_json:options['response_format']={'type':'json_schema','json_schema':{'name':'pgmem_result','schema':guided_json,'strict':True}}
            previous_first=POLICY['first_content_seconds']
            first_limit=180 if self.stage in ('answer_raw','build','retrieve') else 30
            POLICY['first_content_seconds']=first_limit
            try:result=phase(None,'none',None,**options)
            finally:POLICY['first_content_seconds']=previous_first
            for wire in result.get('transport_attempts') or [result]:
                entry=dict(stage=self.stage,ordinal=index,attempt=attempt,status=wire['status'],
                    seconds=wire.get('seconds'),usage=wire.get('usage'),diagnostic=wire.get('diagnostic'),
                    http_status=wire.get('http_status'),timeout_kind=wire.get('timeout_kind'),
                    first_answer_seconds=wire.get('first_answer_seconds'),logged_unix=time.time())
                entry['first_content_limit_seconds']=first_limit
                entry.update({k:wire.get(k) for k in ('headers_seconds','first_event_seconds','first_reasoning_seconds','answer_chars','reasoning_chars')})
                entry['prompt_sha256']=key
                entry.update(native_requested_output_cap=native_limit,api_output_cap=None,
                             finish_reason=wire.get('finish_reason'),incomplete_reason=wire.get('incomplete_reason'))
                with (self.folder/'calls.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(entry)+'\n')
            if result['status']!='complete':
                if transient(result):
                    previous=json.loads((self.folder/'progress.json').read_text(encoding='utf8')) if (self.folder/'progress.json').exists() else {}
                    atomic(self.folder/'progress.json',dict(previous,stage=self.stage,status='retry_wait',attempt=attempt,updated=time.time()))
                    time.sleep(min(120,30*attempt));continue
                self.failure=StopCase('Nonretryable model response: '+result['status']);raise self.failure
            try:
                value=json.loads(result['answer'].strip())
                if guided_json:jsonschema.validate(value,guided_json)
                if not isinstance(value,dict):raise ValueError('Expected object')
            except (ValueError,jsonschema.ValidationError):
                format_failures+=1
                with (self.folder/'validation-errors.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(stage=self.stage,ordinal=index,attempt=attempt,category='model_output_schema'))+'\n')
                if format_failures<3:continue
                self.failure=StopCase('Model output schema failed three attempts; no silent fallback');raise self.failure
            value['_usage']=result.get('usage') or {}
            atomic(cache,value)
            return value


def module_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def worker(case_id,capture=False):
    case=json.loads((OUT/'cases'/(case_id+'.json')).read_text(encoding='utf8'))
    folder=OUT/case_id;folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists() and json.loads((folder/'result.json').read_text())['status']=='complete':return
    started=time.time();client=Client(folder,capture)
    with (folder/'run-history.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(started=started,raw_first_content_seconds=180,build_first_content_seconds=180,capture=capture,graph_resume='rebuild with validated exact-prompt cache'))+'\n')
    location=SOURCE/case['bench']/'pgmem';sys.path.insert(0,str(location))
    cfg=module_file('config_0',location/'config_0.py');cfg.TEMPERATURE=0
    # Do not import the vLLM engine. These helpers and all memory algorithms are official.
    loader=module_file('load_dataset',location/'load_dataset.py')
    if case['bench']=='personamem':
        official=module_file('native_runner',location/'run_experiment.py')
        factor=cfg.CHUNK_FACTOR[case['size']]
        cfg.TIME_PER_CONV_ID_HOURS=24//factor;cfg.CONV_IDS_PER_DAY=factor
        context=loader.PersonaMemContext(0,case['history_id'],0,messages=loader._parse_messages(case['messages'],0))
        pairs=[(official._strip_prefix(u.content,'user'),official._strip_prefix(a.content,'assistant') if a else '',c,t)
               for u,a,c,t in official._get_turn_pairs(context,factor)]
        history='\n'.join(m.role+': '+official._strip_prefix(m.content,m.role) for m in context.messages)
    else:
        turns=[loader._parse_turn(t) for t in case['turns']]
        session=loader.Session(case['history_id'],len({t.conv_id for t in turns}),len(turns),turns=turns)
        pairs=[(u.utterance,a.utterance if a else '',u.conv_id,u.turn_id) for u,a in session.get_turn_pairs()]
        history='\n'.join(t.to_message() for t in turns)
    from generator import GraphGenerator
    generator=GraphGenerator(client,'Nex-N2.6-W8A8',cfg)
    def prompt(memory):
        if case['bench']=='personamem':return generator.build_qa_prompt(case['question'],memory,case['options'])
        return generator.build_qa_prompt(case['question'],memory,'opposed')
    result=dict(id=case_id,status='running',bench=case['bench'],size=case['size'],history_id=case['history_id'],
                history_pairs=len(pairs),history_chars=len(history),gold=case['gold'],arms={},started=started)
    try:
        # Baselines finish before expensive graph construction and remain available if construction fails.
        for arm,material in [('empty',''),('raw',history)]:
            saved=folder/(arm+'.json')
            if saved.exists():result['arms'][arm]=json.loads(saved.read_text(encoding='utf8'));continue
            client.stage='answer_'+arm;t0=time.monotonic();p,s,schema=prompt(material)
            try:
                value=client.generate(p,system_prompt=s,guided_json=schema,max_tokens=cfg.MAX_TOKENS)
                answer=dict(status='complete',answer=value['answer'],usage=value['_usage'],wall_seconds=time.monotonic()-t0,prompt_chars=len(p)+len(s))
            except StopCase as exc:
                answer=dict(status='failed',error=str(exc),wall_seconds=time.monotonic()-t0,prompt_chars=len(p)+len(s))
                client.failure=None  # A rejected full-history baseline must not suppress graph measurement.
            atomic(saved,answer);result['arms'][arm]=answer
        client.stage='build'
        from sentence_transformers import SentenceTransformer
        import spacy
        t0=time.monotonic()
        embed=SentenceTransformer(str(ROOT/'digital_twin_methods/models/all-MiniLM-L6-v2'),device='cpu',local_files_only=True)
        nlp=spacy.load(cfg.SPACY_MODEL)
        result['model_preload_seconds']=time.monotonic()-t0
        from graphmem_module import GraphMemModule
        from graph_store import HeterogeneousGraph
        counter=itertools.count()
        # Reproducible opaque IDs allow exact prompt-cache replay after a restart.
        HeterogeneousGraph.new_node_id=staticmethod(lambda:str(uuid.uuid5(uuid.NAMESPACE_URL,f'{case_id}:{next(counter)}')))
        graph=GraphMemModule(client,'Nex-N2.6-W8A8',cfg,embed_model=embed,nlp=nlp)
        t0=time.monotonic()
        for i,(u,a,conv,turn) in enumerate(pairs):
            atomic(folder/'progress.json',dict(stage='build',pair=i,total=len(pairs),elapsed=time.monotonic()-t0,updated=time.time()))
            graph.process_turn(u,a,conv,turn,0)
            if client.failure:raise client.failure
        graph.finalize_chunk(0)
        if client.failure:raise client.failure
        result['build_wall_seconds']=time.monotonic()-t0
        result['graph_nodes']=graph.get_node_counts();graph.save_snapshot(str(folder/'graph-final'))
        client.stage='retrieve';t0=time.monotonic()
        prepared=graph.prepare_qa(case['question'],case['options']) if case['bench']=='personamem' else graph.prepare_qa(case['question'],subset='opposed')
        result['retrieval_seconds']=time.monotonic()-t0
        atomic(folder/'retrieval.json',dict(memory=prepared.retrieval_result.serialized,retrieved_memories=prepared.retrieved_memories))
        client.stage='answer_pgmem';t0=time.monotonic()
        value=client.generate(prepared.prompt,system_prompt=prepared.system_prompt,guided_json=prepared.schema,max_tokens=cfg.MAX_TOKENS)
        result['arms']['pgmem']=dict(answer=value['answer'],usage=value['_usage'],wall_seconds=time.monotonic()-t0,
                                     memory_chars=len(prepared.retrieval_result.serialized))
        atomic(folder/'pgmem.json',result['arms']['pgmem'])
        result['status']='complete' if all(v.get('status','complete')=='complete' for v in result['arms'].values()) else 'complete_with_failures'
        if case['bench']=='personamem':
            for value in result['arms'].values():value['exact_match']=value.get('answer','').strip().lower()==case['gold']
    except Exception as exc:
        if isinstance(exc,CapturePending):
            atomic(folder/'diagnostics'/'capture-summary.json',dict(id=case_id,status='captured_without_api',
                stage=client.stage,elapsed=time.time()-started))
            return
        result.update(status='failed',failure_stage=client.stage,error_type=type(exc).__name__,error=str(exc)[:160])
    result['wall_seconds']=time.time()-started;result['finished']=time.time()
    atomic(folder/'result.json',result)


def report():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf8'));summary=[]
    for item in manifest['cases']:
        folder=OUT/item['id'];calls=[]
        if (folder/'calls.jsonl').exists():
            for s in (folder/'calls.jsonl').read_text(encoding='utf8').splitlines():
                try:calls.append(json.loads(s))
                except ValueError:pass
        stages={}
        for c in calls:
            stat=stages.setdefault(c['stage'],dict(calls=0,failures=0,known_input_tokens=0,known_output_tokens=0,known_reasoning_tokens=0,missing_reasoning_usage=0,missing_usage=0,request_seconds=0))
            stat['calls']+=1;stat['failures']+=c['status']!='complete';stat['request_seconds']+=c.get('seconds') or 0
            usage=c.get('usage') or {};stat['known_input_tokens']+=usage.get('prompt_tokens') or 0;stat['known_output_tokens']+=usage.get('completion_tokens') or 0
            reasoning=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',usage.get('reasoning_tokens'))
            if isinstance(reasoning,int):stat['known_reasoning_tokens']+=reasoning
            else:stat['missing_reasoning_usage']+=1
            stat['missing_usage']+=not bool(usage)
        row=dict(id=item['id'],stages=stages,status='waiting')
        for name in ['result.json','progress.json']:
            path=folder/name
            if path.exists():
                try:row[name[:-5]]=json.loads(path.read_text(encoding='utf8'))
                except ValueError:pass
        if 'result' in row:row['status']=row['result']['status']
        elif stages:row['status']='running'
        summary.append(row)
    atomic(OUT/'cost-report.json',dict(updated=time.time(),cases=summary,
        completed=sum(r['status']=='complete' for r in summary),expected=6,
        interpretation='Two distinct histories per setting. Build cost is per history; query cost is separate. Retries included, cache hits excluded from new usage. Monetary prices not verified. ImplexConv judge cost not included.'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case');parser.add_argument('--capture',action='store_true');parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    if args.case:worker(args.case,args.capture);return
    if not args.launch:parser.error('Use --launch or --case')
    key=getpass.getpass('Authorized Nex2.6 credential (hidden): ').strip()
    if len(key)<16:raise SystemExit('Credential unavailable')
    os.environ.update(PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',PA_BENCH_ALT_KEY=key);del key
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    def run_case(item):
        folder=OUT/item['id'];folder.mkdir(exist_ok=True)
        with (folder/'worker.log').open('a',encoding='utf8') as log:
            child=subprocess.Popen([sys.executable,'-E','-X','utf8','-B',str(Path(__file__).resolve()),'--case',item['id']],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            while child.poll() is None:
                # Result is persisted after memory close; handle interpreter-shutdown stalls separately.
                if (folder/'result.json').exists():
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
                    break
                time.sleep(5)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    atomic(OUT/'launcher.json',dict(pid=os.getpid(),started=time.time(),max_active_api_calls=6,model='Nex-N2.6-W8A8',effort='none'))
    try:
        with ThreadPoolExecutor(6) as pool:
            futures=[pool.submit(run_case,item) for item in manifest['cases']]
            while not all(f.done() for f in futures):report();time.sleep(5)
            for f in futures:f.result()
        report()
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':main()
