"""Package an active or completed experiment without modifying its raw records."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import warnings
import zipfile

import pandas as pd

from run import HERE, OUT, METHODS, Encoder, lexical, RUN_ID
from memory import dumps, retrieve

SOURCE = HERE.parent / 'upstream/Twin-2K-500-Mega-Study-main/mega_study_evaluation'
sys.path.insert(0, str(SOURCE))
from common.stats_analysis import calculate_accuracy, calculate_correlation_stats

LABELS = dict(empty='Empty',raw='Full history',bm25='BM25',mem0='Mem0',omem='O-Mem')
PACKAGE = HERE/'results'/RUN_ID


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    temporary.replace(path)


def finite(value):
    return float(value) if math.isfinite(value) else None


def stats(pairs,lo,hi):
    frame=pd.DataFrame(pairs,columns=['human','twin'])
    if frame.empty:
        return dict(n=0,accuracy=None,r=None,ci95=None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        corr=calculate_correlation_stats(frame,'human','twin')
    return dict(n=len(frame),accuracy=finite(calculate_accuracy(frame,'human','twin',lo,hi)),
                r=finite(corr['r']),ci95=[finite(corr['CI_lower']),finite(corr['CI_upper'])])


def metrics(targets, predictions):
    output={}
    for m in METHODS:
        method={}
        for group in ('all','repeat','transfer','novel'):
            ts=[t for t in targets if group=='all' or t['stratum']==group]
            rows=[(t,predictions[m,t['id']]) for t in ts]
            valid=[(t,r) for t,r in rows if r['status']=='complete']
            correct=sum(t['gold']==r['prediction'] for t,r in valid)
            method[group]=dict(expected=len(ts),attempted=sum(r['status']!='pending' for _,r in rows),
                               valid=len(valid),correct=correct,exact_accuracy_all=correct/len(ts),
                               exact_accuracy_valid=correct/len(valid) if valid else None)
        pairs={}
        for t in targets:
            r=predictions[m,t['id']]
            if r['status']!='complete':continue
            q=t['question']
            if t['stratum']=='novel':
                name=q['name'].lower()
                group='binary' if name.startswith('bin') else 'attraction' if name.startswith('attr') else 'compromise'
                target='1000AX' if 'printer' in name else 'HD-558' if 'tv' in name else 'X-3A'
                pairs.setdefault(group,[]).append((int(q['options'][t['gold']]==target),int(q['options'][r['prediction']]==target)))
            elif t['stratum']=='transfer':
                pairs.setdefault('consumer_minimalism_Q26',[]).append((t['gold']+1,r['prediction']+1))
            else:
                pairs.setdefault('repeat_'+q['qid'],[]).append((t['gold']+1,r['prediction']+1))
        official={k:stats(pairs.get(k,[]),0,1) for k in ('binary','attraction','compromise')}
        official['consumer_minimalism_Q26']=stats(pairs.get('consumer_minimalism_Q26',[]),1,7)
        method['official_variable_metrics_valid_only']=official
        method['supplementary_repeat_scale_metrics']={k:stats(v,1,7) for k,v in pairs.items() if k.startswith('repeat_')}
        output[LABELS[m]]=method
    return dict(protocol=RUN_ID,planned=750,notes=[
        '精确匹配为补充指标。官方变量准确率 1-MAD/range，Pearson r 和 Fisher 区间调用上游公共评分函数。',
        'Consumer Minimalism 官方 DV Q26 对应 QID25；重复量表 QID36 不在原官方 DV 中，列为补充指标。',
        'Context Effects 使用官方中间选项二元重编码；只计算实际抽中的试次，所以以有效预测的各题型配对样本为分母。不能复现完整问卷的跨试次回归或其它未选 DV。',
        '未完成与失败不纳入官方统计，有效样本分母逐项报告。'],methods=output)


def answer_prompt(t,evidence):
    q=t['question']
    query=q['text']+'\nOptions:\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(q['options']))
    return 'Predict the actual option this individual would choose, using their supplied previous questionnaire answers if useful. Output only the 1-based integer option number.\nPERSONAL HISTORY:\n'+evidence+'\nQUESTION:\n'+query


def package(data, encoder, cached):
    PACKAGE.mkdir(parents=True,exist_ok=True)
    targets=data['targets']
    predictions={}
    answers=[]
    for t in targets:
        q=t['question']
        row=dict(id=t['id'],user=t['user'],study=t['study'],stratum=t['stratum'],question_id=q['qid'],
                 question=q['text'],options=q['options'],gold=q['options'][t['gold']],methods={})
        for m in METHODS:
            p=OUT/'predictions'/m/(t['id']+'.json')
            r=read(p) if p.exists() else dict(status='pending')
            predictions[m,t['id']]=r
            result=dict(status=r['status'],answer=q['options'][r['prediction']] if r['status']=='complete' else None,
                        raw_answer=r.get('answer'),option_index=r['prediction']+1 if r['status']=='complete' else None,
                        correct=r['prediction']==t['gold'] if r['status']=='complete' else None)
            if r['status']=='failed':
                result.update(error=r.get('error'),detail=r.get('detail'),stage=r.get('stage','answer'))
            row['methods'][LABELS[m]]=result
        answers.append(row)
    write(PACKAGE/'answers_by_question.json',dict(experiment=RUN_ID,questions=answers))
    report=metrics(targets,predictions)
    write(PACKAGE/'accuracy_and_official_metrics.json',report)
    hashes=set()
    path=OUT/'calls.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('stage')=='answer':hashes.add((r['user'],r['method'],r['prompt_sha256']))
    profiles={}
    index=[]
    for t in targets:
        item=dict(id=t['id'],user=t['user'],stratum=t['stratum'],methods={})
        for m in ('mem0','omem'):
            path=OUT/'memory'/m/(t['user']+'.json')
            r=predictions[m,t['id']]
            memory_path=f'profiles/{m}/{t["user"]}.json'
            entry=dict(status=r['status'],profile=None,retrieved=None)
            trace=OUT/'memory_traces'/m/(t['user']+'.json')
            trace_path=f'construction_traces/{m}/{t["user"]}.json'
            if trace.exists():
                if trace_path not in profiles:profiles[trace_path]=read(trace)
                entry['construction_trace']=trace_path
            if path.exists():
                if memory_path not in profiles:profiles[memory_path]=read(path)
                entry['profile']=memory_path
                if r['status']!='pending' and r.get('stage') not in ('construct','retrieve'):
                    key=m,t['id']
                    if 'retrieved_evidence' in r:
                        evidence=dumps(r['retrieved_evidence'])
                        digest=hashlib.sha256(answer_prompt(t,evidence).encode()).hexdigest()
                        cached[key]=dict(evidence=r['retrieved_evidence'],prompt_sha256=digest,origin='recorded',
                                         verified=(t['user'],m,digest) in hashes)
                    elif key not in cached:
                        try:
                            q=t['question']; query=q['text']+'\n'+dumps(q['options'])
                            if encoder is None:encoder=Encoder()
                            evidence=retrieve(m,profiles[memory_path],data['histories'][t['user']],query,encoder.rank,lambda h,q,k:lexical(h,q,k,rare=True))
                            digest=hashlib.sha256(answer_prompt(t,evidence).encode()).hexdigest()
                            cached[key]=dict(evidence=json.loads(evidence),prompt_sha256=digest,
                                             origin='offline_reconstruction',verified=(t['user'],m,digest) in hashes)
                        except Exception as e:
                            cached[key]=dict(error=type(e).__name__,detail=str(e)[:200])
                    entry['retrieved']=cached[key]
            elif r['status']=='failed':
                entry['error']=r.get('detail',r.get('error'))
            item['methods'][LABELS[m]]=entry
        index.append(item)
    temporary=PACKAGE/'memory_intermediates.tmp'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.json',json.dumps(dict(experiment=RUN_ID,questions=index),ensure_ascii=False,indent=2))
        for name,obj in profiles.items():
            z.writestr(name,json.dumps(obj,ensure_ascii=False,indent=2))
        z.writestr('README.txt','All 150 question entries; shared user profiles stored once. Retrieved evidence reconstructed offline from actual saved profile and same retrieval implementation; verified=true means answer prompt SHA256 matches a recorded API call. Pending/failed records explicitly marked. Original per-batch model text was not persisted by the already-running process.')
    temporary.replace(PACKAGE/'memory_intermediates.zip')
    count=sum(r['status']!='pending' for r in predictions.values())
    print(f'Packaged {count}/750 terminal predictions and {len(profiles)} user profiles',flush=True)
    return count,encoder


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    data=read(HERE/'dataset.json')
    encoder=None
    cached={}
    last=None
    try:
        while True:
            files=list((OUT/'predictions').glob('*/*.json'))+list((OUT/'memory').glob('*/*.json'))
            stamp=(len(files),max((f.stat().st_mtime_ns for f in files),default=0))
            if stamp!=last or not a.watch:
                count,encoder=package(data,encoder,cached)
                last=stamp
                if count==750:break
            if not a.watch:break
            time.sleep(20)
    finally:
        if encoder:encoder.close()


if __name__=='__main__':main()
