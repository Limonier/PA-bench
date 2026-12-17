"""Small real-model burst probe, isolated from evaluation outputs and costs."""
import json,time,statistics
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from runtime_io import write_json

def run(out):
    from llm import ChatClient
    out=Path(out)/'network-burst';out.mkdir(parents=True,exist_ok=True)
    clients={role:ChatClient(role,ledger=out/(role+'.jsonl')) for role in ['builder','answerer']}
    def execute(role,index):
        result=clients[role].complete([{'role':'user','content':f'Connection check {index}. Reply exactly OK.'}])
        if 'OK' not in result['content'].upper() or result['finish_reason']!='stop':raise RuntimeError('Probe output incomplete')
        return dict(role=role,index=index,seconds=result['seconds'],transport=result['transport'])
    for role in clients:execute(role,-1)
    started=time.monotonic();rows=[]
    with ThreadPoolExecutor(10) as pool:
        futures=[pool.submit(execute,role,i) for i in range(10) for role in clients]
        for f in as_completed(futures):
            rows.append(f.result());write_json(out/'progress.json',dict(completed=len(rows),expected=20,updated=time.time()))
    seconds=time.monotonic()-started;summary=dict(calls=20,concurrency=10,wall_seconds=round(seconds,3),warmup_calls=2,results={})
    for role in clients:
        selected=[r for r in rows if r['role']==role];dur=sorted(r['seconds'] for r in selected)
        summary['results'][role]=dict(successes=len(selected),p50_seconds=statistics.median(dur),p95_seconds=dur[-1],reused_connections=sum(r['transport']['connection_reused'] for r in selected),attempts=sum(r['transport']['attempt'] for r in selected),first_answer_p50=statistics.median(r['transport']['first_answer_seconds'] for r in selected))
    write_json(out/'summary.json',summary);write_json(out/'requests.json',rows)
    print('Network burst completed',json.dumps(summary),flush=True)
    return summary
