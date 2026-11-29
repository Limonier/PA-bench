"""Score the paired context_effects native60 runs and keep per-method official outputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import subprocess
import re
import numpy as np
import pandas as pd
from mega import ROOT, routed_questions, schema_for
from mega_scoring import response_cells


def score(out,manifest,selected=None):
    frozen=json.loads(manifest.read_text(encoding='utf8')); ids={u['id'] for u in frozen['users']}
    rows=pd.read_parquet(ROOT/'data/mega/data/context_effects-00000-of-00001.parquet').set_index('PID')
    cases={pid:routed_questions(json.loads(rows.loc[pid,'survey_json_with_human_response']),schema_for(rows.loc[pid,'survey_text'])) for pid in ids}
    attempted={}
    for line in (out/'results.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        attempted[r['method'],r['id']]=r
    records={key:r for key,r in attempted.items() if r['status']=='complete'}
    methods=selected or json.loads((out/'config.json').read_text(encoding='utf8'))['methods']; by=defaultdict(dict); report={}; details=[]
    for method in methods:
        folder=out/'scoring'/method;folder.mkdir(parents=True,exist_ok=True)
        pred=[r for (m,_),r in records.items() if m==method]
        with (folder/'predictions.jsonl').open('w',encoding='utf8') as f:
            for (m,_),r in attempted.items():
                if m==method:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        for pid in sorted(ids):
            r=records.get((method,pid)); values=[]
            for k,q in cases[pid].items():
                if not re.match(r'^(Bin|Comp|Attr)[._]',q.get('QuestionName',''),re.I):continue
                human=list(response_cells(q,q.get('Answers',{}),labels=True))
                predicted=list(response_cells(q,r['prediction'].get(k,{}).get('Answers',{}),labels=True)) if r else []
                if len(human)!=1:continue
                correct=len(predicted)==1 and predicted[0][2]==human[0][2]
                values.append(int(correct)); details.append({'method':method,'id':pid,'qid':q['QuestionID'],'valid':bool(predicted),'correct':bool(correct)})
            if r and values:by[method][pid]=float(np.mean(values))
        report[method]={'users_expected':len(ids),'users_complete':len(pred),'accuracy_user_macro':float(np.mean(list(by[method].values()))) if by[method] else None,'accuracy_user_macro_all_expected':float(sum(by[method].values())/len(ids)),'official_scoring_denominator':'complete predictions only'}
        if pred and len(ids)>=20:
            with (folder/'official.log').open('w',encoding='utf8') as log:
                cmd=[sys.executable,'-B',str(ROOT/'scripts/mega_scoring.py'),'--study','context_effects','--predictions',str(folder/'predictions.jsonl'),'--output',str(folder/'official'),'--model-label','Nex-N2.6-W8A8']
                report[method]['official_exit_code']=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    for m in methods:
        pair=sorted(set(by[m])&set(by['direct']))
        if pair:
            d=np.asarray([by[m][u]-by['direct'][u] for u in pair])*100; rng=np.random.default_rng(42)
            boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
            comparisons=max(1,len(methods)-1)
            report[m]['vs_direct']={'paired_users':len(pair),'delta_pp':float(d.mean()),'ci95_pp':np.percentile(boot,[2.5,97.5]).tolist(),'familywise_comparisons':comparisons,'familywise_ci_pp':np.percentile(boot,[2.5/comparisons,100-2.5/comparisons]).tolist()}
    (out/'scoring'/'single_choice_items.json').write_text(json.dumps(details,ensure_ascii=False),encoding='utf8')
    (out/'scoring'/'paired_summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Scores written',out/'scoring'/'paired_summary.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--methods',nargs='+');a=p.parse_args();score(a.output.resolve(),a.manifest.resolve(),a.methods)
