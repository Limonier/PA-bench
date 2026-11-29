"""Fresh 300-track, 80-user FingerTip B raw-history baseline; no memory module."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from run_memory_pairing import cases, predict, score, sha
from timed_nex import phase

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127'
SUBSET=ROOT/'data/fingertip_raw_300_nex26_random_20261127.json'


def judge(task,record):
    from score_fingertip import judge_prompt
    import hashlib
    prompt=judge_prompt(task['intentDescription'],record['prediction'])
    r=phase(prompt,'none',None,temperature=0)
    label=r['answer'].strip()
    return {'id':record['id'],'status':'complete' if r['status']=='complete' and label in ('0','1') else 'failed',
        'label':int(label) if label in ('0','1') else None,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'raw':r}


def main():
    work=list(cases('fingertip',SUBSET))
    assert len(work)==300 and len({c['user_id'] for c in work})==80
    if '--check' in sys.argv:
        print('Verified 300 unique tracks, 80 users, 20 strictly prior history events each')
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if '--score' in sys.argv:
        from timed_nex import load_key
        if os.environ.get('PA_BENCH_ALT_MODEL')!='Qwen3.8-27B' or not os.environ.get('PA_BENCH_ALT_KEY'):
            os.environ.update(PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_ALT_KEY=load_key())
    assert os.environ.get('PA_BENCH_ALT_MODEL')==('Qwen3.8-27B' if '--score' in sys.argv else 'Nex-N2.6-W8A8')
    config={'bench':'fingertip','experiment':'B','method':'raw','memory_module':None,'model':'Nex-N2.6-W8A8',
        'effort':'none','judge_model':'Qwen3.8-27B','judge_effort':'none','expected':300,'users':80,
        'seed':20261127,'subset_sha256':sha(SUBSET),'history_count':20,'screenshots':0,'workers':10,
        'answer_token_cap':None,'judge_token_cap':None,'retry_policy':'nonbudget exceptions until complete; preserve every attempt'}
    (OUT/'experiment.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    saved={};attempts={}
    if (OUT/'predictions.jsonl').exists():
        for l in (OUT/'predictions.jsonl').read_text(encoding='utf8').splitlines():
            r=json.loads(l);saved[r['id']]=r;attempts[r['id']]=r['attempt']
    if '--score' in sys.argv:
        probe=phase('Reply only 1','none',30,temperature=0)
        if probe['status']!='complete' or probe['answer'].strip()!='1':
            (OUT/'status.json').write_text(json.dumps({'status':'blocked_judge_service','http_status':probe.get('http_status'),'probe_status':probe['status'],'complete':len(saved)}),encoding='utf8')
            raise RuntimeError('Judge service health gate failed; no mass scoring started')
        (OUT/'status.json').write_text(json.dumps({'status':'scoring','complete':300,'expected':300,'judge_model':'Qwen3.8-27B'}),encoding='utf8')
        score('fingertip',list(saved.values()),OUT,300,10,repeat_failures=True,
            judge_classifier=judge,judge_name='Qwen3.8-27B none substitution, uncapped output')
        result=json.loads((OUT/'scores.json').read_text(encoding='utf8'))
        assert result['valid_predictions']==result['SR1_judged']==300
        (OUT/'status.json').write_text(json.dumps({'status':'complete','complete':300,'expected':300,'notion_sync':'pending'}),encoding='utf8')
        print('FINGERTIP_B_SCORE_COMPLETE',flush=True)
        return
    while True:
        pending=[c for c in work if saved.get(c['id'],{}).get('status')!='complete']
        if not pending:break
        with (OUT/'predictions.jsonl').open('a',encoding='utf8') as f,ThreadPoolExecutor(10) as pool:
            jobs={pool.submit(predict,'fingertip','raw',c,OUT,answer_limit=None,
                answer_effort='none',concise_reasoning=True):c for c in pending}
            for future in as_completed(jobs):
                r=future.result();i=r['id'];attempts[i]=attempts.get(i,0)+1;r['attempt']=attempts[i]
                saved[i]=r;f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
                (OUT/'status.json').write_text(json.dumps({'status':'generating','saved':len(saved),
                    'complete':sum(x['status']=='complete' for x in saved.values()),'expected':300,'updated':time.time()}),encoding='utf8')
                print(i,r['status'],'attempt',r['attempt'],flush=True)
        if any(r.get('status') in ('budget_exceeded','thinking_budget') for r in saved.values()):
            raise RuntimeError('Unexpected budget stop; do not silently retry budget failures')
        if any(r['status']!='complete' for r in saved.values()):time.sleep(30)
    env=dict(os.environ,USE_TORCH='1',USE_TF='0',USE_FLAX='0',PYTHONUTF8='1',MPLCONFIGDIR=str(OUT/'scoring-cache'))
    from timed_nex import load_key
    env.update(PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_ALT_KEY=load_key())
    (OUT/'status.json').write_text(json.dumps({'status':'scoring','complete':300,'expected':300}),encoding='utf8')
    subprocess.run([str(ROOT/'.fingertip-venv/Scripts/python.exe'),'-E','-X','utf8','-B',str(Path(__file__).resolve()),'--score'],env=env,cwd=ROOT,check=True)
    scores=json.loads((OUT/'scores.json').read_text(encoding='utf8'))
    assert scores['valid_predictions']==scores['SR1_judged']==300
    (OUT/'status.json').write_text(json.dumps({'status':'complete','complete':300,'expected':300,'notion_sync':'pending'}),encoding='utf8')
    print('FINGERTIP_B_NEX26_COMPLETE',flush=True)


if __name__=='__main__':main()
