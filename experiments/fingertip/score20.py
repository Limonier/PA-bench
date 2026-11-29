"""Score fixed predictions and compare with the same twenty raw-baseline items."""
import csv
import argparse
import getpass
import json
import os
from pathlib import Path
from runtime import ROOT, configure

configure()
from run_memory_pairing import score, fingertip_tasks
from run_fingertip_b_nex26_random300 import judge

BASE=Path(os.environ.get('FINGERTIP_EVAL_BASE',str(ROOT/'results/fingertip-memory-profile20-nex26-20261127')))
SUBSET=Path(os.environ.get('FINGERTIP_EVAL_SUBSET',str(ROOT/'data/fingertip_memory_profile20_20261127.json')))
RAW=ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127'


def latest(path):
    return {r['id']:r for s in path.read_text(encoding='utf8').splitlines() if s.strip() for r in [json.loads(s)]}


def summarize_rows(rows):
    summary={}
    for m in ('raw','omem','mem0'):
        valid=[r for r in rows if r[m+'_status']=='complete']
        judged=[r[m+'_SR1'] for r in valid if r[m+'_SR1'] is not None]
        sims=[r[m+'_Sim1'] for r in valid if r[m+'_Sim1'] is not None]
        summary[m]=dict(n=len(rows),valid=len(valid),judged=len(judged),correct=sum(judged),
            SR1=sum(judged)/len(judged) if judged else None,
            SR1_all=sum(judged)/len(rows) if rows else None,Sim1=sum(sims)/len(sims) if sims else None)
    for m in ('omem','mem0'):
        summary[m]['gains']=[r['id'] for r in rows if r['raw_SR1']==0 and r[m+'_SR1']==1]
        summary[m]['losses']=[r['id'] for r in rows if r['raw_SR1']==1 and r[m+'_SR1']==0]
    return summary


def main():
    assert os.environ.get('PA_BENCH_ALT_MODEL')=='Qwen3.8-27B'
    assert os.environ.get('PA_BENCH_ALT_KEY')
    os.environ['PA_BENCH_RESILIENT']='1'
    ids=json.loads(SUBSET.read_text(encoding='utf8'))['fingertip']['ids']
    count=len(ids)
    predictions={m:latest(BASE/m/'predictions.jsonl') for m in ('omem','mem0')}
    for method in predictions:
        score('fingertip',list(predictions[method].values()),BASE/method,count,10,
              judge_classifier=judge,judge_name='Qwen3.8-27B none; unchanged B semantic-equivalence rubric')
    gold={r['id']:r['intentDescription'] for r in fingertip_tasks()}
    predictions['raw']=latest(RAW/'predictions.jsonl')
    labels={m:latest((RAW if m=='raw' else BASE/m)/'sr1-items.jsonl') for m in ('raw','omem','mem0')}
    similarities={m:{r['id']:r['Sim1'] for r in json.loads(((RAW if m=='raw' else BASE/m)/'sim1-items.json').read_text(encoding='utf8'))} for m in ('raw','omem','mem0')}
    rows=[]
    for key in ids:
        row=dict(id=key,gold=gold[key])
        for m in ('raw','omem','mem0'):
            r=predictions[m][key];j=labels[m].get(key,{})
            row.update({m+'_prediction':r.get('prediction',''),m+'_status':r['status'],
                        m+'_SR1':j.get('label') if j.get('status')=='complete' else None,
                        m+'_Sim1':similarities[m].get(key)})
        rows.append(row)
    summary=summarize_rows(rows)
    common=[r for r in rows if all(r[m+'_status']=='complete' and r[m+'_SR1'] is not None for m in ('raw','omem','mem0'))]
    inherited={r['id'] for r in predictions['mem0'].values() if r.get('inherited_from')}
    comparison=dict(summary=summary,common_judged=summarize_rows(common),
        new_tracks=summarize_rows([r for r in rows if r['id'] not in inherited]),items=rows)
    (BASE/'answer-comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf8')
    with (BASE/'answer-comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=BASE)
    parser.add_argument('--subset',type=Path,default=SUBSET)
    parser.add_argument('--credential-stdin',action='store_true')
    args=parser.parse_args()
    BASE=args.output.resolve();SUBSET=args.subset.resolve()
    if args.credential_stdin:
        key=getpass.getpass('Authorized Qwen credential (hidden): ').strip()
        if len(key)<16:raise SystemExit('Credential unavailable')
        os.environ.update(PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_ALT_KEY=key)
        del key
    main()
