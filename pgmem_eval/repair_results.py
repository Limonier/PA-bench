"""Preserve original runs; repair four empty generations and rescore separately."""
import ast,collections,getpass,hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'digital_twin_methods/.deps')]
os.environ.update(TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from runtime_io import write_json
ORIGINAL=ROOT/'runs/qwen38-nex26-20261201'
OUT=ORIGINAL/'corrected-v2'

def rows(path):return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
def save_rows(path,values):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in values),encoding='utf8')
def official_functions(name,names,namespace):
 source=(ROOT/'scoring_sources'/name).read_text(encoding='utf8')
 tree=ast.parse(source);tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
 assert len(tree.body)==len(names)
 exec(compile(tree,name,'exec'),namespace)
 return namespace

def locomo_scorer():
 import regex,numpy as np,string
 from nltk.stem import PorterStemmer
 return official_functions('locomo_evaluation.py',{'normalize_answer','f1_score','f1','eval_question_answering'},dict(regex=regex,np=np,string=string,Counter=collections.Counter,ps=PorterStemmer()))

def main():
 OUT.mkdir(exist_ok=True)
 keys=json.loads(getpass.getpass('Authorized model credentials (hidden): '))
 os.environ.update(PGMEM_EVAL_BUILDER_KEY=keys['builder'],PGMEM_EVAL_ANSWERER_KEY=keys['answerer']);del keys
 log=(OUT/'repair.log').open('a',encoding='utf8',buffering=1);sys.stdout=log;sys.stderr=log
 import run,manifest,build,score
 from llm import ChatClient
 from bench import build_key
 originals={b:rows(ORIGINAL/'answers'/b/'answers.jsonl') for b in ['longmemeval','locomo']}
 targets=[(b,r) for b,rs in originals.items() for r in rs if not r['prediction'].strip()]
 assert len(targets)==4
 write_json(OUT/'status.json',dict(stage='reconstruct_prompts',targets=[r['qid'] for b,r in targets]))
 embed,nlp=build.resources('hf');prompts=[]
 for bench in originals:
  instances=manifest.instances(bench);wanted={r['qid'] for b,r in targets if b==bench}
  graphkeys={build_key(instances[q]) for q in wanted};loaded={}
  for old in originals[bench]:
   instance=instances[old['qid']];key=build_key(instance)
   if key not in graphkeys:continue
   if key not in loaded:loaded[key]=build.module_from_snapshot(ORIGINAL/'build'/bench/run._safe(key)/'graph',embed,nlp)
   # Replay prior retrievals in the original order: retrieval counters are stateful.
   prepared=loaded[key].prepare_qa(instance.question,options=[])
   if old['qid'] in wanted:
    p,s=run.answer_prompt(instance,prepared.retrieval_result.serialized or 'No memory available.')
    prompts.append((bench,old,p,s))
 answerer=ChatClient('answerer',ledger=OUT/'rerun-ledger.jsonl',overrides={'max_tokens':None})
 import model_transport,functools
 original_stream=model_transport.stream
 model_transport.stream=functools.partial(original_stream,first=360,total=900)
 def repair(item):
  bench,old,p,s=item;dest=OUT/'reruns'/(run._safe(old['qid'])+'.json')
  if dest.exists():return json.loads(dest.read_text(encoding='utf8'))
  result=answerer.complete([{'role':'system','content':s},{'role':'user','content':p}])
  if not result['content'].strip() or result['finish_reason']!='stop':raise RuntimeError('Uncapped rerun incomplete: '+old['qid'])
  fixed=dict(old,prediction=result['content'].strip(),usage=result['usage'],seconds=result['seconds'],finish_reason=result['finish_reason'],repair_protocol='same model/effort/prompt; API max_tokens omitted only for four reruns',prompt_sha256=hashlib.sha256((s+'\0'+p).encode()).hexdigest())
  write_json(dest,fixed);print('repaired',old['qid'],flush=True);return fixed
 write_json(OUT/'status.json',dict(stage='rerun_answers',targets=4))
 fixed={}
 with ThreadPoolExecutor(4) as pool:
  for future in as_completed([pool.submit(repair,item) for item in prompts]):
   row=future.result();fixed[row['qid']]=row
 repaired={b:[fixed.get(x['qid'],x) for x in rs] for b,rs in originals.items()}
 model_transport.stream=original_stream
 assert sum(a['prediction']!=b['prediction'] for bench in originals for a,b in zip(originals[bench],repaired[bench]))==4
 assert all(x['prediction'].strip() for rs in repaired.values() for x in rs)
 write_json(OUT/'status.json',dict(stage='rescore_locomo'))
 raw=json.loads((ROOT/'data/locomo10.json').read_text(encoding='utf8'));qa={f"{s['sample_id']}#{i}":q for s in raw for i,q in enumerate(s['qa'])}
 official=locomo_scorer();inputs=[]
 for x in repaired['locomo']:
  q=qa[x['qid']];inputs.append(dict(q,answer=q.get('answer',''),prediction=x['prediction']))
 values,_,_=official['eval_question_answering'](inputs,eval_key='prediction')
 for x,value in zip(repaired['locomo'],values):
  q=qa[x['qid']];x['qtype']={1:'multi-hop',2:'temporal',3:'open-domain',4:'single-hop',5:'adversarial'}[q['category']]
  x.update(official_score=float(value),official_category=q['category'],score_rule='official LoCoMo category-specific scorer; original PGMem generation prompt retained')
  if q['category']==5:x.update(f1=None,exact=None,contains=None)
  else:x.update(score.score_answer(x['prediction'],str(q['answer'])))
 save_rows(OUT/'answers/locomo/answers.jsonl',repaired['locomo'])
 for bench in repaired:
  retrieval=rows(ORIGINAL/'retrieval'/bench/'retrieval.jsonl')
  if bench=='locomo':
   for x in retrieval:x['qtype']={1:'multi-hop',2:'temporal',3:'open-domain',4:'single-hop',5:'adversarial'}[qa[x['qid']]['category']]
  save_rows(OUT/'retrieval'/bench/'retrieval.jsonl',retrieval)
 write_json(OUT/'status.json',dict(stage='rescore_longmemeval',judge='Qwen3.8-27B (substitute judge, official rubric)'))
 template=official_functions('longmemeval_evaluate_qa.py',{'get_anscheck_prompt'},{})['get_anscheck_prompt']
 judge=ChatClient('builder',ledger=OUT/'judge-ledger.jsonl')
 def judge_one(x):
  dest=OUT/'judgments'/(run._safe(x['qid'])+'.json')
  if dest.exists():return json.loads(dest.read_text(encoding='utf8'))
  p=template(x['qtype'],x['question'],x['gold'],x['prediction'],abstention=x['qid'].endswith('_abs'))
  for attempt in range(3):
   result=judge.complete([{'role':'user','content':p}])
   text=result['content'].strip().lower().strip('. ')
   if text in ('yes','no') and result['finish_reason']=='stop':
    row=dict(qid=x['qid'],judgment=text,correct=text=='yes',judge='Qwen3.8-27B',rubric='official LongMemEval prompt',usage=result['usage']);write_json(dest,row);return row
  raise RuntimeError('Invalid judge output: '+x['qid'])
 judgments={}
 with ThreadPoolExecutor(8) as pool:
  for future in as_completed([pool.submit(judge_one,x) for x in repaired['longmemeval']]):
   j=future.result();judgments[j['qid']]=j
   write_json(OUT/'status.json',dict(stage='rescore_longmemeval',judged=len(judgments),expected=120))
 for x in repaired['longmemeval']:
  x.update(score.score_answer(x['prediction'],x['gold']));x['judge_correct']=int(judgments[x['qid']]['correct'])
 save_rows(OUT/'answers/longmemeval/answers.jsonl',repaired['longmemeval'])
 result=dict(protocol=dict(reruns=4,original_valid_answers_preserved=2102,rerun_max_tokens=None,answer_model='Nex-N2.6-W8A8',answer_effort='medium',judge='Qwen3.8-27B (substitute)',locomo_generation='original free-answer prompt; scorer exact official rules; not full official generation protocol'),coverage={b:len(v) for b,v in repaired.items()},locomo=score.aggregate(repaired['locomo'],group_keys=('qtype',),metrics=('official_score',)),locomo_overall=score.aggregate(repaired['locomo'],group_keys=('bench',),metrics=('official_score',)),longmemeval=score.aggregate(repaired['longmemeval'],group_keys=('qtype',),metrics=('judge_correct','f1','exact','contains')),longmemeval_overall=score.aggregate(repaired['longmemeval'],group_keys=('bench',),metrics=('judge_correct','f1','exact','contains')))
 write_json(OUT/'scores.json',result);write_json(OUT/'status.json',dict(stage='complete',answers=2106,nonempty=2106,reruns=4,judge_valid=120));print('Correction complete',json.dumps(result),flush=True)

if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  traceback.print_exc();write_json(OUT/'status.json',dict(stage='failed',details='See repair.log'));raise
