"""Four-arm frozen Mega pilot; preparation and scoring are offline."""
import argparse
import getpass
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'isolated_abcd')]
from mega import parse_prediction, routed_questions, schema_for
from mega_scoring import response_cells
from scorer import retrieve
from timed_nex import phase

BASE = ROOT / 'results/mega-three-baselines-nex26-none-20261127/combined-100u-after-completion'
OUT = ROOT / 'diagnose/runs/mega-choice-pairs'
MODEL = 'Nex-N2.6-W8A8'
ARMS = ('empty', 'own', 'other', 'memory')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def digest(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = OUT / 'plan.json'
    if frozen.exists():
        return read(frozen)
    manifest = ROOT / 'isolated_abcd/mega_three_baselines_combined_100x60_20261127.json'
    pilot = read(ROOT / 'diagnose/pilot_ids.json')
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == pilot['source_sha256']['isolated_abcd/' + manifest.name]
    users = read(manifest)['users']
    records = {}
    for line in (BASE / 'results.jsonl').open(encoding='utf8'):
        row = json.loads(line)
        if row['status'] == 'complete':
            records[row['method'], row['id']] = row
    histories = {u['id']: dict(u['history']) for u in users}
    plan = []
    for user in users:
        pid = user['id']
        if pid not in pilot['mega']['pilot_ids']:
            continue
        own = histories[pid]
        # Count exact (historical question, answer) matches among 60 records.
        donor = max((i for i in histories if i != pid),
                    key=lambda i: (sum(histories[i].get(k) == v for k, v in own.items()), i))
        case = dict(id=pid, donor=donor, template=user['prompt_template'], survey=user['survey_text'])
        for arm, history in [('own', own), ('other', histories[donor])]:
            pairs = retrieve(history, case['survey'], 'bm25')
            assert len(pairs) == 8
            case[arm] = '\n'.join(f'{k.split("|", 1)[-1]}\nAnswer: {v}' for k, v in pairs)
            case[arm + '_keys'] = [k for k, v in pairs]
        old = records['bm25', pid]
        for evidence_file in BASE.parent.glob(f'*/bm25/{user["user_id"]}/attempt-*/evidence.txt'):
            evidence = evidence_file.read_text(encoding='utf8')
            if digest(case['template'].replace('__FROZEN_PERSONA__', evidence)) == old['answer_prompt_sha256']:
                case['own'] = evidence
                case['own_source'] = str(evidence_file.relative_to(ROOT))
                del case['own_keys']
                break
        for arm, source, evidence in [('own', 'bm25', case['own']), ('empty', 'empty', '[Empty Persona Profile]')]:
            old = records[source, pid]
            assert old['model'] == MODEL and digest(case['template'].replace('__FROZEN_PERSONA__', evidence)) == old['answer_prompt_sha256']
            case[arm + '_prediction'] = old['prediction']
        # Common evidence ceiling in Unicode characters; raw inputs remain whole.
        case['ceiling'] = max(len(case['own']), len(case['other']))
        plan.append(case)
    assert len(plan) == 30
    plan_path = OUT / 'plan.json'
    if plan_path.exists():
        assert read(plan_path) == plan
    else:
        save(plan_path, plan)
    return plan


def ask(prompt):
    row = phase(None, 'none', int(os.getenv('MEGA_PAIR_TIMEOUT','150')), temperature=0, messages=[{'role':'user', 'content':prompt}])
    if row['status'] != 'complete' or not row['answer'].strip():
        raise RuntimeError(str((row['status'], row.get('http_status'), row.get('error_type'))))
    return row['answer'].strip()


def run(case, arm):
    prefix = case['id'] + '-' + arm
    target = OUT / (prefix + '.json')
    if target.exists():
        return True
    try:
        evidence = case['other']
        if arm == 'memory':
            cache = OUT / (prefix + '-evidence.json')
            if not cache.exists():
                memory = ask('Extract a short factual decision memory from these eight records only. Preserve concrete conditions, selected options, trade-offs and exceptions. Avoid unsupported traits. Write only the memory in English, under 180 words.\n' + case['own'])
                save(cache, memory)
            evidence = read(cache)[:case['ceiling']]
        prompt = case['template'].replace('__FROZEN_PERSONA__', evidence)
        answer = ask(prompt)
        prediction = parse_prediction(answer, case['survey'], {})
        save(target, dict(evidence=evidence, prompt_hash=digest(prompt), prediction=prediction))
        print(prefix, 'complete', flush=True)
        return True
    except Exception as exc:
        print(prefix, 'failed', type(exc).__name__, str(exc)[:110], flush=True)
        return False


def score(plan):
    import pandas as pd
    rows = pd.read_parquet(ROOT/'data/mega/data/context_effects-00000-of-00001.parquet').set_index('PID')
    items = []
    for c in plan:
        pid = c['id']
        qs = routed_questions(json.loads(rows.loc[pid, 'survey_json_with_human_response']), schema_for(c['survey']))
        preds = {m:c[m + '_prediction'] for m in ('own','empty')}
        for m in ('other','memory'):
            path = OUT / (pid + '-' + m + '.json')
            if path.exists():
                preds[m] = read(path)['prediction']
        for k,q in qs.items():
            if not q['QuestionName'].lower().startswith(('bin.','attr.','comp.','bin_','attr_','comp_')):
                continue
            gold, = response_cells(q,q['Answers'],labels=True)
            choices = {m:list(response_cells(q,p[k]['Answers'],labels=True))[0][2] for m,p in preds.items()}
            items.append(dict(id=pid, qid=q['QuestionID'], name=q['QuestionName'], gold=gold[2], choices=choices))
    assert len(items) == 90
    save(OUT/'items.json',items)
    report = {}
    for left,right in [('own','empty'),('other','empty'),('memory','empty'),('own','other'),('memory','own')]:
        paired = [i for i in items if left in i['choices'] and right in i['choices']]
        if not paired:
            continue
        changes = Counter()
        by_user = {}
        for i in paired:
            a,b = (int(i['choices'][m] == i['gold']) for m in (left,right))
            changes[a,b] += 1
            by_user.setdefault(i['id'], []).append(a-b)
        assert all(len(ds)==3 for ds in by_user.values())
        delta = np.array([np.mean(ds)*100 for ds in by_user.values()])
        boot = np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(axis=1)
        report[left+' vs '+right] = dict(users=len(delta), items=len(paired), left_hits=changes[1,0]+changes[1,1], right_hits=changes[0,1]+changes[1,1], corrected=changes[1,0], regressed=changes[0,1], delta_pp=delta.mean(), ci95_pp=np.percentile(boot,[2.5,97.5]).tolist())
    save(OUT/'paired.json',report)
    summary = ['# Mega-Study 配对诊断', '',
               '冻结的 30 人，每人三道单选。指标为与本人原始选项标签完全一致。按用户自助抽样一万次，区间是逐项 95% 区间，未作多重比较校正。', '',
               '| 条件 | 有效配对人数 | 左组命中 | 右组命中 | 纠正 | 改错 | 差值（百分点） | 95% 区间 |',
               '|---|---:|---:|---:|---:|---:|---:|---|']
    for label, stats in report.items():
        lo, hi = stats['ci95_pp']
        summary.append(f"| {label} | {stats['users']} | {stats['left_hits']}/{stats['items']} | {stats['right_hits']}/{stats['items']} | {stats['corrected']} | {stats['regressed']} | {stats['delta_pp']:+.2f} | [{lo:.2f}, {hi:.2f}] |")
    summary += ['', 'empty 是空历史，own 是本人 BM25 八条原文，other 是相似他人八条原文，memory 是同一模型从 own 的八条记录抽出的决策记忆。相似度只按合法历史中题目与回答完全相同的条数计算。冻结计划保存实际输入，复用的预测通过完整提示词哈希核验。',
                '', '每一对用户的原文和记忆使用共同字符上限，实际长度不等。压缩比较包含输入变短的影响。各组固定模型、目标问卷和选项顺序，检索查询为整份问卷。']
    summary.extend(['', '## 按题型描述', '', '| 题型 | empty | own | other | memory |','|---|---:|---:|---:|---:|'])
    for group in ('bin','comp','attr'):
        subset = [i for i in items if i['name'].lower().startswith(group)]
        rates = []
        for arm in ARMS:
            valid = [i for i in subset if arm in i['choices']]
            rates.append(f"{sum(i['choices'][arm] == i['gold'] for i in valid)}/{len(valid)}")
        summary.append('| ' + ' | '.join([group, *rates]) + ' |')
    common = [i for i in items if all(m in i['choices'] for m in ARMS)]
    summary += ['', '## 四组共同有效题与缺失敏感性', '',
                '| 条件 | 共同有效题命中 | 全 90 题可能命中范围 |',
                '|---|---:|---:|']
    for m in ARMS:
        hits = sum(i['choices'].get(m) == i['gold'] for i in items)
        missing = sum(m not in i['choices'] for i in items)
        shared_hits = sum(i['choices'][m] == i['gold'] for i in common)
        summary.append(f'| {m} | {shared_hits}/{len(common)} | {hits}–{hits+missing} |')
    (OUT/'report.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    plan=prepare()
    if args.live:
        assert sys.stdin.isatty()
        os.environ['PA_BENCH_ALT_MODEL']=MODEL
        os.environ['PA_BENCH_ALT_KEY']=getpass.getpass('Nex credential (hidden): ')
        pending=[(c,m) for c in plan for m in ('other','memory') if not (OUT/(c['id']+'-'+m+'.json')).exists()]
        if pending:
            for _ in range(2):
                with ThreadPoolExecutor(8) as pool:
                    pending=[job for job,ok in zip(pending,pool.map(lambda job:run(*job),pending)) if not ok]
                if not pending:
                    break
    score(plan)
