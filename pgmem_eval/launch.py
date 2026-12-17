"""Run the frozen evaluation sequentially, keeping credentials in memory."""
import ctypes,getpass,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'digital_twin_methods/.deps')]
from runtime_io import write_json
os.environ.update(TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
secrets=json.loads(getpass.getpass('Authorized model credentials (hidden): '))
os.environ.update(PGMEM_EVAL_BUILDER_KEY=secrets['builder'],PGMEM_EVAL_ANSWERER_KEY=secrets['answerer'])
del secrets
run_id='qwen38-nex26-20261201'
out=ROOT/'runs'/run_id;out.mkdir(parents=True,exist_ok=True)
log=(out/'launcher.log').open('a',encoding='utf8',buffering=1)
sys.stdout=log;sys.stderr=log
print('Launch attempt',time.time(), 'pid',os.getpid(),flush=True)
def status(**kw):
 write_json(out/'launcher.json',dict(pid=os.getpid(),updated=time.time(),**kw))
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
try:
 from llm import ChatClient
 for role in ['builder','answerer']:
  status(stage='healthcheck',role=role)
  c=ChatClient(role,ledger=out/'healthcheck-ledger.jsonl')
  while True:
   try:
    response=c.complete([{'role':'user','content':'Reply with OK only.'}]);break
   except Exception as exc:
    import urllib.error
    if isinstance(exc,urllib.error.HTTPError) and exc.code in (400,401,403,404,422):raise
    status(stage='network_retry_wait',role=role,error_type=type(exc).__name__)
    print(role,'network unavailable; retrying healthcheck in 60 seconds',flush=True)
    time.sleep(60)
  if not response['content'] or response['finish_reason']!='stop':raise RuntimeError(role+' healthcheck incomplete')
  if role=='answerer' and response['effort_effective']!='medium':raise RuntimeError('Answerer medium mode unsupported; refusing silent fallback')
  print(role,'healthcheck complete',flush=True)
 import run
 if '--stress' in sys.argv:
  status(stage='network_burst',concurrency=10)
  from probe_network import run as probe
  probe(out)
 from argparse import Namespace
 for bench in ['longmemeval','locomo']:
  args=Namespace(run=run_id,bench=bench,limit=0,embed='hf',workers=8,variants='',log_calls=False)
  attempt=0
  while True:
   attempt+=1;status(stage='build',bench=bench,round=attempt)
   run.cmd_build(args)
   summary=json.loads((out/('build_'+bench+'.json')).read_text(encoding='utf8'))
   with (out/'build_rounds.jsonl').open('a',encoding='utf8') as f:
    f.write(json.dumps(dict(summary,bench=bench,round=attempt,updated=time.time()))+'\n')
   if not summary['failed']:break
   status(stage='build_retry_wait',bench=bench,round=attempt,failed=summary['failed'])
   time.sleep(min(120,30*attempt))
  for stage,func in [('retrieve',run.cmd_retrieve),('answer',run.cmd_answer)]:
   status(stage=stage,bench=bench);func(args)
 run.cmd_score(args);status(stage='complete')
except Exception:
 traceback.print_exc();status(stage='failed',details='See launcher.log; no credentials recorded')
finally:
 ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
