"""Offline extraction of the realized Wave Split records, in survey-flow order."""
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'isolated_abcd'))
from dataio import rows, choices


def decode(value):
    return json.loads(value) if isinstance(value, str) else value


def wave_of_repeated(block, q):
    name = block.strip().lower()
    qid = q['QuestionID']
    if qid in ('QID288', 'QID289', 'QID290', 'QID287'):
        return 1
    if qid == 'QID291':
        return 2
    if qid == 'QID196' or name.startswith('product preferences'):
        return 3
    for wave, prefixes in (
        (1, ('base', 'outcome', 'sunk', 'allais', 'false consensus')),
        (2, ('disease', 'linda', 'anchoring', 'absolute', 'myside')),
        (3, ('less is more', 'proportion', 'wta/wtp', 'probability matching')),
    ):
        if name.startswith(prefixes):
            return wave
    raise ValueError((block, qid))


def record(wave, block, q, serial):
    return dict(id=f'w{wave}-{serial:04d}-{q["QuestionID"]}', wave=wave,
                block=block.strip(), **{k: copy.deepcopy(v) for k, v in q.items()})


def partition(row):
    base, old, late = map(decode, (row['wave1_3_persona_json'],
                                  row['wave4_Q_wave1_3_A'], row['wave4_Q_wave4_A']))
    assert [len(base), len(old), len(late)] == [13, 18, 18]
    w = defaultdict(list)
    serial = Counter()
    def add(wave, block, q, dest):
        serial[wave] += 1
        dest.append(record(wave, block, q, serial[wave]))
    for i, b in enumerate(base):
        wave = 1 if i < 5 else 2 if i < 10 else 3
        for q in b['Questions']:
            add(wave, b['BlockName'], q, w[wave])
    # False consensus self is embedded in Wave 1 economic preference block.
    # Original questionnaire places it after the other economic preferences.
    group_order = {
        1: ['false consensus','base','outcome','sunk','allais','non-experimental'],
        2: ['disease','linda','anchoring - african','anchoring - redwood','absolute','myside','non-experimental'],
        3: ['less is more','proportion dominance 1','proportion dominance 2','wta/wtp','probability matching','non-experimental','product preferences'],
    }
    extra = defaultdict(list)
    for b in old:
        for q in b['Questions']:
            wave = wave_of_repeated(b['BlockName'], q)
            name = b['BlockName'].strip().lower()
            rank = next(i for i, prefix in enumerate(group_order[wave]) if name.startswith(prefix))
            extra[wave].append((rank, b['BlockName'], q))
    for wave in (1, 2, 3):
        for _, block, q in sorted(extra[wave], key=lambda x: x[0]):
            add(wave, block, q, w[wave])
    # Both matrices share a page: include both at W1; withhold both at W4.
    cut = max(i for i,q in enumerate(w[1]) if q['QuestionID'] in ('QID288','QID289')) + 1
    prefix4 = []
    stopped = False
    for b in late:
        for q in b['Questions']:
            if q['QuestionID'] in ('QID288','QID289'):
                stopped = True
            if not stopped:
                add(4, b['BlockName'], q, prefix4)
    assert stopped and {q['QuestionID'] for q in w[1][cut:]} == {'QID290'}
    out = dict(initial=w[1][:cut], update1=w[1][cut:] + w[2], update2=w[3] + prefix4)
    assert not any(q['wave']==4 and q['QuestionID'] in ('QID288','QID289') for part in out.values() for q in part)
    return out


def main():
    targets = json.loads((ROOT/'mega_wave_mem0_100'/'targets_full_interval_v2.json').read_text(encoding='utf8'))['targets']
    by_user = defaultdict(list)
    for t in targets:
        by_user[t['user']].append(t)
    users = {}
    for row in rows(list((ROOT/'data/twin/wave_split/chunks').glob('*.parquet')),
                    ['pid','wave1_3_persona_json','wave4_Q_wave1_3_A','wave4_Q_wave4_A']):
        uid = str(row['pid'])
        if uid not in by_user:
            continue
        hist = partition(row)
        initial_answers = {q['qid']: a for q,a in choices(hist['initial'])}
        # choices() expects block wrappers or question objects; all records retain original keys.
        for target in by_user[uid]:
            assert initial_answers[target['question']['qid']] == target['early']
        assert len({q['id'] for part in hist.values() for q in part}) == sum(map(len,hist.values()))
        users[uid] = hist
    assert len(users) == 50 and Counter(t['stratum'] for t in targets) == {'stable':50,'changed':50}
    for name, obj in [('questions.json',[{k:t[k] for k in ('id','user','question')} for t in targets]),
                      ('gold.json',targets), ('histories.json',users)]:
        (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    print('users',len(users),'targets',len(targets))
    for stage in ('initial','update1','update2'):
        counts = [len(h[stage]) for h in users.values()]
        print(stage,'min/max',min(counts),max(counts),'total',sum(counts))


if __name__ == '__main__':
    main()
