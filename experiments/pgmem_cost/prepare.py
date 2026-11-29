"""Freeze two distinct-history questions per official benchmark, without model calls."""
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import types

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'research_sources/pgmem-bench-pinned'
DATA=ROOT/'digital_twin_methods/upstream/pgmem'
OUT=ROOT/'results/pgmem-native-cost6-nex26-none-20261129-v2'
SEED=2026112902


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')


def main():
    if (OUT/'manifest.json').exists():raise RuntimeError('Frozen manifest already exists; do not resample')
    rng=random.Random(SEED);cases=[];inputs={}
    for size in ('32k','128k'):
        questions=DATA/'personamem/dataset'/f'questions_{size}.csv'
        contexts=DATA/'personamem/dataset'/f'shared_contexts_{size}.jsonl'
        rows=list(csv.DictReader(questions.open(encoding='utf-8-sig')))
        groups={}
        for r in rows:groups.setdefault(r['shared_context_id'],[]).append(r)
        selected=rng.sample(sorted(groups),2)
        messages={}
        with contexts.open(encoding='utf8') as f:
            for line in f:
                value=json.loads(line)
                for key in selected:
                    if key in value:messages[key]=value[key]
        for n,key in enumerate(selected):
            q=rng.choice(groups[key]);cutoff=int(float(q['end_index_in_shared_context']))
            visible=messages[key][:cutoff]
            assert visible and len(visible)==cutoff and len(ast.literal_eval(q['all_options']))==4
            case=dict(id=f'personamem-{size}-{n+1}',bench='personamem',size=size,question_id=q['question_id'],
                history_id=key,question=q['user_question_or_message'],options=ast.literal_eval(q['all_options']),
                gold=q['correct_answer'].strip('() ').lower(),question_type=q['question_type'],
                cutoff=cutoff,messages=visible,reported_context_tokens=int(q['context_length_in_tokens']))
            cases.append(case)
        inputs[str(questions.relative_to(ROOT))]=sha(questions);inputs[str(contexts.relative_to(ROOT))]=sha(contexts)
    datafile=DATA/'implexconv/dataset/implexconv/ImplexConv_opposed_processed.json.gz'
    with gzip.open(datafile,'rt',encoding='utf8') as f:sessions=json.load(f)
    for n,session in enumerate(rng.sample(sessions,2)):
        q=rng.choice(session['qa'])
        cases.append(dict(id=f'implexconv-opposed-{n+1}',bench='implexconv',size='opposed',
            history_id=session['metadata']['session_id'],question=q['question'],gold=q['answer'],options=[],
            turns=session['conversations'],question_id=session['qa'].index(q)))
    inputs[str(datafile.relative_to(ROOT))]=sha(datafile)
    source_hashes={str(p.relative_to(SOURCE)):sha(p) for p in SOURCE.rglob('*.py')}
    for case in cases:write(OUT/'cases'/(case['id']+'.json'),case)
    manifest=dict(seed=SEED,model='Nex-N2.6-W8A8',effort='none',temperature=0,
        api_output_token_cap=None,raw_first_content_seconds=180,other_first_content_seconds=30,
        calibration_archive='results/pgmem-native-cost6-nex26-none-20261129',
        methods=['empty','raw','pgmem'],source_commit='879a7a964f898c2f654977f871041bf20d09c7ca',
        source_sha256=source_hashes,input_sha256=inputs,
        cases=[{k:v for k,v in c.items() if k not in ('messages','turns','gold','options','question')} for c in cases],
        sampling='Two uniformly sampled distinct history IDs, then one random question per history; no short-history filtering',
        constraints='Only question-visible history; official PersonaMem chunk factors; no fabricated user history or future answers',
        cost='Wire attempts include retries. Cached responses have zero newly incurred usage. Provider missing usage is unknown, not zero.',
        concurrency='Six isolated case processes, synchronous requests per case, hence at most six simultaneous API calls',
        monetary_cost='No verified price schedule; report API tokens, calls and wall time without invented currency estimates')
    write(OUT/'manifest.json',manifest)
    print(json.dumps({'cases':[{k:v for k,v in c.items() if k in ('id','reported_context_tokens','cutoff')} for c in cases],
                      'source_files':len(source_hashes),'data_hashes':len(inputs)}))


if __name__=='__main__':main()
