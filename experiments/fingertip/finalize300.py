"""Finish the single router-format failure, score, and align all four arms."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from pilot300 import ROOT, OUT, SUBSET, PYTHON, latest, write

def main():
    keys=re.findall(r'export\s+INF_API_KEY\s*=\s*"([^"]+)"',(ROOT/'LLM_used.md').read_text(encoding='utf8'))
    assert len(keys)>=2
    ids=json.loads(SUBSET.read_text(encoding='utf8'))['fingertip']['ids']
    assert len(ids)==len(set(ids))==300
    assert all(r['status']=='complete' for r in latest(OUT/'mem0/predictions.jsonl').values())
    env=dict(os.environ,PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',PA_BENCH_ALT_KEY=keys[0],PA_BENCH_REUSE_HTTPS='1',PYTHONUTF8='1')
    rows=latest(OUT/'omem/predictions.jsonl')
    missing=[i for i in ids if rows[i]['status']!='complete']
    assert set(missing)<= {'suggestion:000450'}, missing
    patch=ROOT/'digital_twin_methods/upstream/O-Mem/memory_chain/memory_manager.py'
    write(OUT/'tail-recovery-protocol.json',dict(created=time.time(),target=missing,
        repair='Parse valid event router object followed by Reasoning; preserve its Action and Target',
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),
        history_budget_and_prompts='unchanged',api_concurrency=2,track_workers=1))
    if missing:
        row=dict(rows[missing[0]],recovery_state='deferred',retry_not_before_unix=time.time(),
                 administrative_retry_reset='User authorized router format repair; original attempt preserved')
        with (OUT/'omem/predictions.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        args=[str(PYTHON),'-E','-X','utf8','-B','-u',str(ROOT/'experiments/fingertip/run.py'),
              '--method','omem','--subset',str(SUBSET),'--limit','300','--api-concurrency','2','--track-workers','1',
              '--network-policy','resilient','--omem-evidence','profile','--optimization','prefetch',
              '--resume','--retry-until-complete','--output',str(OUT/'omem')]
        with (OUT/'tail-recovery.log').open('a',encoding='utf8') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            complete_since=None
            while child.poll() is None:
                n=sum(r['status']=='complete' for r in latest(OUT/'omem/predictions.jsonl').values())
                write(OUT/'status.json',dict(status='recovering_omem_tail',pid=child.pid,valid={'omem':n,'mem0':300},updated=time.time()))
                if n==300:
                    complete_since=complete_since or time.monotonic()
                    if time.monotonic()-complete_since>=30:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],check=True)
                        break
                time.sleep(5)
        assert all(r['status']=='complete' for r in latest(OUT/'omem/predictions.jsonl').values()), 'Tail not completed; inspect tail-recovery.log'
    env.update(PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_ALT_KEY=keys[1])
    write(OUT/'status.json',dict(status='scoring_all',valid={'omem':300,'mem0':300},updated=time.time()))
    subprocess.run([str(PYTHON),'-E','-X','utf8','-B','-u',str(ROOT/'experiments/fingertip/score20.py'),
                    '--output',str(OUT),'--subset',str(SUBSET)],cwd=ROOT,env=env,check=True)
    folders={'raw':ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127',
             'raw_gpg':ROOT/'results/fingertip-gpg300-nex26-none-20261127','raw_omem':OUT/'omem','raw_mem0':OUT/'mem0'}
    summary={};items={i:{'id':i} for i in ids}
    raw_predictions=latest(folders['raw']/'predictions.jsonl')
    for method,folder in folders.items():
        predictions=latest(folder/'predictions.jsonl');labels=latest(folder/'sr1-items.jsonl')
        sims={r['id']:r['Sim1'] for r in json.loads((folder/'sim1-items.json').read_text(encoding='utf8'))}
        assert set(predictions)==set(ids)
        for i in ids:
            assert predictions[i]['status']==labels[i]['status']=='complete'
            assert predictions[i]['history_ids']==raw_predictions[i]['history_ids']
            items[i][method]={'prediction':predictions[i]['prediction'],'SR1':labels[i]['label'],'Sim1':sims[i]}
        summary[method]={'valid':300,'judged':300,'correct':sum(labels[i]['label'] for i in ids),
                         'SR1':sum(labels[i]['label'] for i in ids)/300,'Sim1':sum(sims[i] for i in ids)/300}
    write(OUT/'four-arm-evaluation.json',dict(summary=summary,items=list(items.values()),
          protocol='Same frozen 300 tracks, raw20, zero screenshots, Nex2.6 none, Qwen none SR1; existing valid judge labels reused',
          scores_are_descriptive=True))
    write(OUT/'status.json',dict(status='complete',valid={'omem':300,'mem0':300},expected=600,all_four_arms_judged=300,updated=time.time()))
    print('FOUR_ARM_EVALUATION',json.dumps(summary),flush=True)

if __name__=='__main__':main()
