"""Score frozen P0 sample. --baseline-only never calls a service."""
import argparse,json,os,sys,subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
FOLD=HERE/'pilot_ids.json'
STRATA=HERE/'strata_eval_only.json'
OLD_F=ROOT/'results/fingertip-B-raw300-nex26-none-random-20261127'
OLD_M=ROOT/'results/mega-three-baselines-nex26-none-20261127/combined-100u-after-completion'
MEGA=ROOT/'isolated_abcd/mega_three_baselines_combined_100x60_20261127.json'
ARMS=('E','R','S','B','H_auto','M')

def read(p):return json.loads(p.read_text(encoding='utf8'))
def lines(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x] if p.exists() else []
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')

def aggregate(rows,key='correct'):
    groups=defaultdict(list)
    for r in rows:
        groups[str(r['user'])].append(float(r[key]))
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None

def paired(left,right):
    a={(r['id'],r.get('qid','')):r for r in left}
    b={(r['id'],r.get('qid','')):r for r in right}
    diffs=defaultdict(list);wins=losses=0
    for k in a.keys()&b.keys():
        d=int(a[k]['correct'])-int(b[k]['correct'])
        diffs[a[k]['user']].append(d);wins+=d==1;losses+=d==-1
    if not diffs:return None
    d=np.array([np.mean(v)*100 for v in diffs.values()])
    boot=np.random.default_rng(42).choice(d,(10000,len(d)),replace=True).mean(axis=1)
    return {'users':len(d),'items':sum(map(len,diffs.values())),'delta_pp':float(d.mean()),'ci95_pp':np.percentile(boot,[2.5,97.5]).tolist(),'corrected':wins,'regressed':losses}

def report(rows,baseline='E'):
    out={}
    for a in sorted({r['arm'] for r in rows}):
        group=[r for r in rows if r['arm']==a]
        valid=[r for r in group if r['valid']]
        out[a]=dict(n=len(group),valid=len(valid),user_macro=aggregate(group),
                    valid_user_macro=aggregate(valid),correct=sum(r['correct'] for r in group))
        if group and 'sim1' in group[0]:
            out[a]['sim1_all']=aggregate(group,'sim1')
        for ref in (baseline,'R','B'):
            other=[r for r in rows if r['arm']==ref]
            if other and ref!=a:
                out[a]['vs_'+ref]=paired(group,other)
                out[a]['vs_'+ref+'_joint_valid']=paired(valid,[r for r in other if r['valid']])
    return out

def prior():
    m=read(FOLD); strata=read(STRATA)['finger_pilot_strata_eval_only']
    ids=set(m['fingertip']['pilot_ids'])
    jud={r['id']:r for r in lines(OLD_F/'sr1-items.jsonl')}
    sim={r['id']:r['Sim1'] for r in read(OLD_F/'sim1-items.json')}
    saved={r['id']:r for r in lines(OLD_F/'predictions.jsonl')}
    fr=[]
    for i in sorted(ids):
        j=jud[i]; pred=saved[i]
        fr.append(dict(id=i,user=str(pred['user_id']),arm='R',valid=j['status']=='complete',
                       correct=int(j.get('label')==1),sim1=sim[i],stratum=strata[i]))
    wanted=set(m['mega']['pilot_ids'])
    mr=[dict(id=r['id'],qid=r['qid'],user=r['id'],arm={'empty':'E','direct':'R','bm25':'B_native'}[r['method']],
             valid=r['valid'],correct=int(r['correct'])) for r in read(OLD_M/'scoring/single_choice_items.json') if r['id'] in wanted]
    assert len(fr)==60 and len(mr)==270
    return fr,mr

def baseline(out):
    fr,mr=prior()
    data={'fingertip':report(fr),'fingertip_by_stratum':{k:report([r for r in fr if r['stratum']==k]) for k in sorted({r['stratum'] for r in fr})},
          'mega_native60':report(mr),'scope':'Existing predictions only; no new model calls. B_native is original unadjusted budget.'}
    write(out/'baseline_summary.json',data)
    print(json.dumps(data,ensure_ascii=False,indent=2))

def finger_score(out,workers):
    from fingertip_data import tasks
    from run_p0 import use_model
    from timed_nex import phase
    from score_fingertip import compute_sim1,judge_prompt
    records={(r['id'],r['method']):r for r in lines(out/'fingertip_predictions.jsonl')}
    if not records:return []
    task_map={r['id']:r for r in tasks()}
    strata=read(STRATA)['finger_pilot_strata_eval_only']
    old,_=prior(); savedold={r['id']:r for r in old}
    valid=[dict(r,id=f'{a}|{i}') for (i,a),r in records.items() if r['status']=='complete' and not (a=='R' and r.get('reused'))]
    targets={r['id']:task_map[r['id'].split('|',1)[1]] for r in valid}
    scores={}
    simpath=out/'finger_sim1.json'
    if simpath.exists():scores=read(simpath)
    missing=[r for r in valid if r['id'] not in scores]
    if missing:
        scores.update({r['id']:r['Sim1'] for r in compute_sim1(missing,targets)})
        write(simpath,scores)
    judgepath=out/'finger_judgments.jsonl'
    judgments={r['id']:r for r in lines(judgepath)}
    def judge(rec):
        i=rec['id']
        try:
            p=judge_prompt(targets[i]['intentDescription'],rec['prediction'])
            r=phase(p,'none',180,temperature=0)
            ans=r.get('answer','').strip()
            return dict(id=i,status='complete' if r['status']=='complete' and ans in ('0','1') else 'failed',label=int(ans) if ans in ('0','1') else None)
        except Exception as e:return dict(id=i,status='failed',label=None,error=type(e).__name__)
    pending=[r for r in valid if judgments.get(r['id'],{}).get('status')!='complete']
    if pending:
        use_model('Qwen3.8-27B')
        probe=phase('Reply only 1','none',30,temperature=0)
        if probe['status']!='complete' or probe.get('answer','').strip()!='1':raise RuntimeError('Judge health check failed')
        for retry in range(2):
            if not pending:break
            with ThreadPoolExecutor(workers) as pool,judgepath.open('a',encoding='utf8') as f:
                for future in as_completed([pool.submit(judge,r) for r in pending]):
                    r=future.result();judgments[r['id']]=r;f.write(json.dumps(r)+'\n');f.flush()
            pending=[r for r in pending if judgments[r['id']]['status']!='complete']
    result=[]
    for (i,a),r in records.items():
        if a=='R' and r.get('reused'):
            result.append(savedold[i]);continue
        key=f'{a}|{i}';j=judgments.get(key,{})
        result.append(dict(id=i,user=str(r['user_id']),arm=a,valid=r['status']=='complete' and j.get('status')=='complete',
                           correct=int(r['status']=='complete' and j.get('label')==1),sim1=scores.get(key,0.),stratum=strata[i]))
    return result

def mega_score(out):
    records=lines(out/'mega_predictions.jsonl')
    if not records:return []
    wanted=set(read(FOLD)['mega']['pilot_ids'])
    manifest=read(MEGA);manifest['users']=[u for u in manifest['users'] if u['id'] in wanted]
    sub=out/'mega_scoring';sub.mkdir(exist_ok=True)
    write(sub/'manifest.json',manifest)
    (sub/'results.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in records)+'\n',encoding='utf8')
    methods=sorted({r['method'] for r in records})
    subprocess.run([str(ROOT/'.mega-venv/Scripts/python.exe'),'-B',str(ROOT/'scripts/score_mega_method_native60.py'),
                    '--manifest',str(sub/'manifest.json'),'--output',str(sub),'--methods',*methods],cwd=ROOT,check=True)
    return [dict(id=r['id'],qid=r['qid'],user=r['id'],arm=r['method'],valid=r['valid'],correct=int(r['correct']))
            for r in read(sub/'scoring/single_choice_items.json')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline-only',action='store_true');p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();out=args.out.resolve()
    if not out.is_relative_to(HERE/'runs') or out==HERE/'runs':raise ValueError('Output outside diagnose/runs')
    out.mkdir(parents=True,exist_ok=True)
    if args.baseline_only:baseline(out);return
    fr=finger_score(out,args.workers);mr=mega_score(out)
    write(out/'paired_items.json',{'fingertip':fr,'mega':mr})
    report_out={'fingertip':report(fr),'fingertip_by_stratum':{k:report([r for r in fr if r['stratum']==k]) for k in sorted({r['stratum'] for r in fr})},
                'mega':report(mr),'human_H':'not annotated; H_auto is same-model blind retrieval'}
    write(out/'paired_summary.json',report_out)
    print('Saved paired_summary.json')
if __name__=='__main__':main()

