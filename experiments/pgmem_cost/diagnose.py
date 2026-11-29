"""Bounded transport/format probes; credentials remain in process environment."""
import getpass,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'digital_twin_methods/.deps')]
from timed_nex import _phase
from network_recovery import POLICY
import jsonschema
out=ROOT/'results/pgmem-native-cost6-nex26-none-20261129-v2'
os.environ.update(PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',PA_BENCH_ALT_KEY=getpass.getpass('Authorized Nex credential (hidden): '))
pending=json.loads((out/'personamem-32k-2/diagnostics/pending-request.json').read_text(encoding='utf8'))
schema=pending['schema'];jsonschema.Draft202012Validator.check_schema(schema)
folder=out/'recovery-diagnostics';folder.mkdir(exist_ok=True)
for name,messages,fmt in [
 ('health',[{'role':'user','content':'Return a JSON object with ok set to true.'}],{'type':'json_object'}),
 ('strict',pending['messages'],{'type':'json_schema','json_schema':{'name':'pgmem_result','schema':schema,'strict':True}}),
 ('json_object',pending['messages'],{'type':'json_object'})]:
 policy=dict(POLICY,first_content_seconds=90,total_seconds=120)
 row=_phase(None,'none',None,messages=messages,temperature=0,max_tokens=None,response_format=fmt,network_policy=policy)
 if name!='health' and row.get('status')=='complete':
  try:jsonschema.validate(json.loads(row['answer']),schema);row['original_schema_valid']=True
  except Exception as e:row['original_schema_valid']=False;row['schema_error']=str(e)[:300]
 (folder/(name+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(dict(probe=name,**{k:row.get(k) for k in ['status','http_status','seconds','first_answer_seconds','first_reasoning_seconds','answer_chars','reasoning_chars','original_schema_valid','timeout_kind']})),flush=True)
