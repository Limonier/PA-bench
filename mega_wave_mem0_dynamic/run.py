"""Explicit opt-in runner; default is an offline validation only."""
import argparse
import concurrent.futures as futures
import getpass
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mega_stratified150'))
import transport
from run import Encoder, parse_option

METHODS = ('empty','raw_t0','raw_t2','mem0_t0','mem0_t2')


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'))


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(dump(x), encoding='utf8')
    tmp.replace(p)


def parse_json(s):
    s = s.strip()
    if s.startswith('```'):
        s = re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$', '', s)
    return json.loads(s)


def apply_patch(old, ops, delta):
    allowed = {q['id'] for q in delta}
    state = {m['id']:dict(m) for m in old}
    next_id = max((int(i[1:]) for i in state), default=0)
    touched = set()
    assert isinstance(ops,list)
    for op in ops:
        action = op['op']
        if action == 'NONE':
            continue
        assert action in ('ADD','UPDATE','DELETE')
        refs = op['sources']
        assert isinstance(refs,list) and refs and all(r in allowed for r in refs)
        if action == 'ADD':
            next_id += 1
            mid = f'm{next_id:04d}'
        else:
            mid = op['id']
            assert mid in state and mid not in touched
        touched.add(mid)
        if action == 'DELETE':
            del state[mid]
            continue
        assert isinstance(op['text'],str) and op['text'].strip()
        state[mid] = dict(id=mid,text=op['text'].strip(),
                          sources=list(dict.fromkeys(state.get(mid,{}).get('sources',[])+refs)))
    return list(state.values())


def construct(old, delta, initial):
    instruction = (
        'Extract compact atomic decision-relevant observations in one pass. Capture explicit preferences, '
        'stable habits, tradeoffs and concrete ratings, including both benefit and risk ratings by technology. '
        'Do not invent facts or infer changes without evidence. Distinguish reported answers from generalizations. '
        'Preserve separate facts for risk and benefit. Return a JSON array only. Every operation has op and '
        'sources (nonempty list of NEW record ids). ADD has text; UPDATE has existing id and replacement text; '
        'DELETE has existing id; NONE may omit other fields. Use ADD only for new facts, UPDATE for changed or '
        'refined facts, DELETE only for directly contradicted or invalid facts, NONE for unchanged evidence. '
        'Do not overwrite unrelated facts. Output only operations, never the entire old profile. '
        + ('Initial build: use ADD only; preserve concrete evidence and meaningful atomic facts. ' if initial else
           'Incremental batch: existing facts remain unless changed. Return sparse patches only. ')
    )
    return instruction+'\nCURRENT MEMORY:\n'+dump(old)+'\nNEW HISTORY (chronological records):\n'+dump(delta)


def ask_checked(prompt, effort, model, validate):
    # Fixed 300 s watchdog per request (previous experiment's final recovery policy).
    # Retry network/SSL/DNS and malformed model outputs; no token limit.
    errors = []
    for attempt in range(4):
        try:
            response = transport.ask(prompt,effort,model=model)
            return validate(response['answer']), response, errors
        except Exception as exc:
            errors.append(dict(type=type(exc).__name__,detail=str(exc),timing=getattr(exc,'timing',{})))
            if isinstance(exc,TimeoutError) and 'no token' in str(exc):
                break
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(dump(errors))


def outcome(path, task):
    if path.exists() and load(path).get('status') == 'ok':
        return load(path)
    start = time.monotonic()
    try:
        row = dict(status='ok', **task())
    except Exception as exc:
        row = dict(status='failed', error=type(exc).__name__, detail=str(exc))
    row['seconds'] = time.monotonic()-start
    save(path,row)
    print(path.parent.name,path.stem,row['status'],flush=True)
    return row


def profile(out, uid, h):
    old = []
    states = {}
    for stage, delta in h.items():
        def task():
            def validate(answer):
                ops = parse_json(answer)
                if stage=='initial':
                    assert all(op['op'] in ('ADD','NONE') for op in ops)
                state=apply_patch(old,ops,delta)
                assert state or old, 'empty initial profile'
                return ops,state
            (ops,state), response, errors = ask_checked(construct(old,delta,stage=='initial'),'none',transport.QWEN,validate)
            return dict(memory=state,operations=ops,input_ids=[q['id'] for q in delta],response=response,retries=errors)
        row = outcome(out/'memory'/uid/(stage+'.json'),task)
        if row['status']!='ok':
            break
        old=row['memory']
        states[stage]=old
    return states


def predict(out, t, method, evidence, encoder=None):
    q = t['question']
    query=q['text']+'\nOptions:\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(q['options']))
    def task():
        context = encoder.rank(evidence,query,12) if encoder is not None and evidence else evidence
        prompt=('Predict the actual option this individual would choose, using their supplied previous '
                'questionnaire answers if useful. Output only the 1-based integer option number.\nPERSONAL HISTORY:\n'
                + (dump(context) if context else '(none)')+'\nQUESTION:\n'+query)
        pred,response,errors=ask_checked(prompt,'medium',transport.MODEL,lambda a:parse_option(a,q['options']))
        return dict(index=pred,answer=q['options'][pred],response=response,retries=errors,
                    retrieved=context if encoder is not None else None)
    return outcome(out/'predictions'/method/(t['id']+'.json'),task)


def report(out, gold):
    answers = {}
    metric = {}
    for t in gold:
        entry = {}
        for method in METHODS:
            p=out/'predictions'/method/(t['id']+'.json')
            entry[method]=load(p) if p.exists() else {'status':'pending'}
        answers[t['id']]=dict(question=t['question'],stratum=t['stratum'],early=t['early'],gold=t['late'],methods=entry)
    for method in METHODS:
        metric[method]={}
        for stratum in ('all','stable','changed'):
            selected=[a for a in answers.values() if stratum=='all' or a['stratum']==stratum]
            valid=[a for a in selected if a['methods'][method]['status']=='ok']
            distances=[abs(a['methods'][method]['index']-a['gold'])/(len(a['question']['options'])-1) for a in valid]
            metric[method][stratum]=dict(total=len(selected),valid=len(valid),
                accuracy=sum(d==0 for d in distances)/len(valid) if valid else None,
                normalized_ordinal_score=1-sum(distances)/len(valid) if valid else None)
    paired={}
    for before,after in (('raw_t0','raw_t2'),('mem0_t0','mem0_t2'),
                         ('raw_t2','mem0_t2'),('raw_t0','mem0_t0')):
        by_stratum={}
        for stratum in ('all','stable','changed'):
            pairs=[a for a in answers.values() if (stratum=='all' or a['stratum']==stratum)
                   and all(a['methods'][m]['status']=='ok' for m in (before,after))]
            cells=Counter()
            gains=[]
            for a in pairs:
                b,c=(a['methods'][m]['index'] for m in (before,after))
                g=a['gold']
                cells['correct_to_correct' if b==g and c==g else 'correct_to_wrong' if b==g else
                      'wrong_to_correct' if c==g else 'wrong_to_wrong']+=1
                gains.append((abs(b-g)-abs(c-g))/(len(a['question']['options'])-1))
            by_stratum[stratum]=dict(valid_pairs=len(pairs),transitions=dict(cells),
                accuracy_gain=(cells['wrong_to_correct']-cells['correct_to_wrong'])/len(pairs) if pairs else None,
                normalized_ordinal_gain=sum(gains)/len(pairs) if pairs else None)
        paired[before+'_to_'+after]=by_stratum
    save(out/'answers_by_question.json',answers)
    save(out/'accuracy_report.json',dict(metrics=metric,paired=paired))
    with zipfile.ZipFile(out/'memory_intermediates.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (out/'memory').rglob('*.json'):
            z.write(p,p.relative_to(out))
        for t in gold:
            uid=t['user']
            index={}
            for stage in ('initial','update1','update2'):
                p=out/'memory'/uid/(stage+'.json')
                index[stage]=str(p.relative_to(out)).replace('\\','/') if p.exists() else None
            z.writestr('targets/'+t['id']+'.json',dump(dict(user=uid,profiles=index,
                       retrieved={m:answers[t['id']]['methods'][m].get('retrieved') for m in ('mem0_t0','mem0_t2')})))


def offline():
    qs, gold, histories = (load(HERE/n) for n in ('questions.json','gold.json','histories.json'))
    assert len(qs)==len(gold)==100 and len(histories)==50
    assert Counter(t['stratum'] for t in gold)=={'stable':50,'changed':50}
    for h in histories.values():
        assert set(h)=={'initial','update1','update2'}
        assert [len(a) for a in h.values()]==[89,64,101]
        assert [q['wave'] for rows in h.values() for q in rows]==sorted(q['wave'] for rows in h.values() for q in rows)
        assert not any(q['wave']==4 and q['QuestionID'] in ('QID288','QID289') for rows in h.values() for q in rows)
    d=[{'id':'x'}]
    m=apply_patch([], [{'op':'ADD','text':'likes tea','sources':['x']}],d)
    m=apply_patch(m,[{'op':'UPDATE','id':m[0]['id'],'text':'likes coffee','sources':['y']}],[{'id':'y'}])
    assert m[0]['text']=='likes coffee' and m[0]['sources']==['x','y']
    assert not apply_patch(m,[{'op':'DELETE','id':m[0]['id'],'sources':['z']}],[{'id':'z'}])
    assert parse_option('2',['a','b'])==1
    print('OFFLINE CHECK OK: 100 questions, 50 users, 3 chronological stages, patch and parser validated.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='explicitly authorize model calls')
    parser.add_argument('--run-id',default='wave100')
    args=parser.parse_args()
    offline()
    if not args.run:
        return
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):
        parser.error('invalid run id')
    for key in ('MEGA150_QWEN_KEY','MEGA150_KEY'):
        if not os.environ.get(key):
            os.environ[key]=getpass.getpass(key+': ')
    transport.IDLE_SECONDS=300
    qs,gold,hs=(load(HERE/n) for n in ('questions.json','gold.json','histories.json'))
    out=HERE/'results'/args.run_id
    out.mkdir(parents=True,exist_ok=True)
    transport.HEARTBEAT=str(out/'heartbeat.json')
    enc=Encoder()
    try:
        with futures.ThreadPoolExecutor(max_workers=10) as pool:
            profiles=dict(zip(hs,pool.map(lambda u:profile(out,u,hs[u]),hs)))
            tasks=[]
            for t in qs:
                h=hs[t['user']]
                s=profiles[t['user']]
                tasks.extend((t,m,ev,None) for m,ev in (
                    ('empty',[]),('raw_t0',h['initial']),('raw_t2',h['initial']+h['update1']+h['update2'])))
                for m,stage in (('mem0_t0','initial'),('mem0_t2','update2')):
                    if stage in s:
                        tasks.append((t,m,s[stage],enc))
            list(pool.map(lambda a:predict(out,*a),tasks))
    finally:
        enc.close()
        report(out,gold)


if __name__=='__main__':
    main()
