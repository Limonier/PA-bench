"""Package the original-protocol predictions plus explicitly marked recovery variants."""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault('MEGA150_RUN_ID','mega150-qwen-v2')
from run import HERE,OUT,METHODS
from package_results import metrics,write,LABELS

DEST=OUT.parent/'completion_recovery'

def main():
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    recovered=json.loads((DEST/'selected.json').read_text(encoding='utf8')) if (DEST/'selected.json').exists() else []
    selected={(r['method'],r['id']):r for r in recovered if r['status']=='complete'}
    predictions={}
    questions=[]
    used=[]
    for t in data['targets']:
        q=t['question']; result=dict(id=t['id'],user=t['user'],study=t['study'],stratum=t['stratum'],
                                    question_id=q['qid'],question=q['text'],options=q['options'],gold=q['options'][t['gold']],methods={})
        for m in METHODS:
            row=json.loads((OUT/'predictions'/m/(t['id']+'.json')).read_text(encoding='utf8'))
            original_status=row['status']
            variant=selected.get((m,t['id']))
            if original_status!='complete' and variant:
                assert 0<=variant['prediction']<len(q['options'])
                row=variant
                used.append(dict(method=m,id=t['id'],variant=variant['variant'],prediction=variant['prediction']))
            predictions[m,t['id']]=row
            detail=dict(status=row['status'],original_status=original_status,
                        answer=q['options'][row['prediction']] if row['status']=='complete' else None,
                        raw_answer=row.get('answer'),option_index=row['prediction']+1 if row['status']=='complete' else None,
                        correct=row['prediction']==t['gold'] if row['status']=='complete' else None)
            if variant and original_status!='complete':
                detail['recovery_variant']=variant['variant']
                detail['recovery_message_sha256']=variant.get('message_sha256',variant.get('prompt_sha256'))
            if row['status']=='failed':detail.update(error=row.get('error'),detail=row.get('detail'))
            result['methods'][LABELS[m]]=detail
        questions.append(result)
    report=metrics(data['targets'],predictions)
    report['protocol']='mega150-qwen-v2-expanded-recovery'
    report['original_protocol']='mega150-qwen-v2'
    report['notes'].append('补齐版复用原协议有效预测，加入同模型同证据的明确标记提示词包装恢复；按固定尝试顺序取第一次有效结果，与真人答案无关。')
    report['recovered_variants']=used
    write(DEST/'answers_by_question.json',dict(experiment=report['protocol'],questions=questions))
    write(DEST/'accuracy_and_official_metrics.json',report)
    shutil.copy2(OUT.parent/'memory_intermediates.zip',DEST/'memory_intermediates.zip')
    print('Expanded result:',sum(r['status']=='complete' for r in predictions.values()),'/750; variants',len(used))

if __name__=='__main__':main()
