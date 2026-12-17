"""Offline retrieval rescore with actual seed membership, preserving original files."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'digital_twin_methods/.deps')]
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import run,build,manifest,retrieve,score
from bench import build_key
from runtime_io import write_json
original=ROOT/'runs/qwen38-nex26-20261201';out=original/'corrected-v2'
log=(out/'retrieval-rescore.log').open('w',encoding='utf8',buffering=1);sys.stdout=log;sys.stderr=log
from concurrent.futures import ThreadPoolExecutor,as_completed
import threading
embed,nlp=build.resources('hf');allrows=[]
class MemoEmbed:
 def __init__(self,base):self.base=base;self.cache={};self.lock=threading.Lock()
 def encode(self,text,**kw):
  key=(type(text).__name__,str(text),repr(sorted(kw.items())))
  with self.lock:cached=self.cache.get(key)
  if cached is None:
   cached=self.base.encode(text,**kw)
   with self.lock:self.cache[key]=cached
  return cached.copy()
embed=MemoEmbed(embed)
for bench in ['longmemeval','locomo']:
 target=out/'retrieval'/bench/'retrieval.jsonl'
 if bench=='longmemeval' and '--locomo-only' in sys.argv:
  allrows.extend(json.loads(s) for s in target.read_text(encoding='utf8').splitlines() if s.strip());continue
 instances=manifest.instances(bench);groups={}
 for qid,instance in instances.items():groups.setdefault(build_key(instance),[]).append(instance)
 counter=[0];lock=threading.Lock()
 def process_group(item):
  key,items=item;module=build.module_from_snapshot(original/'build'/bench/run._safe(key)/'graph',embed,nlp);result=[]
  for instance in items:
   result.extend(retrieve.evaluate_instance(module,instance,run.CONFIG['retrieval_ablation']['variants']))
   with lock:
    counter[0]+=1;write_json(out/'retrieval-rescore-status.json',dict(stage='running',bench=bench,completed=counter[0],expected=len(instances)))
  return result
 with target.with_suffix('.tmp').open('w',encoding='utf8') as f,ThreadPoolExecutor(8) as pool:
  for future in as_completed([pool.submit(process_group,item) for item in groups.items()]):
   rs=future.result();allrows.extend(rs)
   for row in rs:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 target.with_suffix('.tmp').replace(target)
doc=json.loads((out/'scores.json').read_text(encoding='utf8'))
doc['retrieval_by_variant']=score.aggregate(allrows,group_keys=('bench','variant'),metrics=('session_recall','pair_recall','graph_contrib','aps_contrib','pre_evidence_ratio'))
doc['retrieval_by_qtype']=score.aggregate(allrows,group_keys=('bench','variant','qtype'),metrics=('session_recall','pair_recall','graph_contrib'))
doc['retrieval_note']='graph_contrib is gold-session coverage via non-seed final nodes (excluding chosen seeds and APS); diagnostic, not a causal ablation effect'
write_json(out/'scores.json',doc);write_json(out/'retrieval-rescore-status.json',dict(stage='complete',rows=len(allrows)))
