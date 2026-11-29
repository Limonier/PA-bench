"""Freeze pilot IDs only. Never call a model or expose gold to the reader."""
import csv
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SEED = 20261127
FINGER = ROOT / 'data/fingertip_raw_300_nex26_random_20261127.json'
SUPPORT = ROOT / 'results/fingertip-history-support-20261127/per-question.csv'
MEGA = ROOT / 'isolated_abcd/mega_three_baselines_combined_100x60_20261127.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    ids = set(json.loads(FINGER.read_text(encoding='utf-8'))['fingertip']['ids'])
    rows = list(csv.DictReader(SUPPORT.open(encoding='utf-8-sig', newline='')))
    rows = [r for r in rows if r['id'] in ids]
    assert {r['id'] for r in rows} == ids and len(rows) == len(ids) == 300
    pools = {'repeat': [], 'class_only': [], 'novel_class': []}
    for r in rows:
        assert r['exact20'] in ('True', 'False') and r['class20'] in ('True', 'False')
        group = 'repeat' if r['exact20'] == 'True' else 'class_only' if r['class20'] == 'True' else 'novel_class'
        pools[group].append(r)
    rng = random.Random(SEED)
    picked, people = [], set()
    evaluation_only = {}
    for group, pool in pools.items():
        pool = sorted(pool, key=lambda r: r['id'])
        rng.shuffle(pool)
        group_rows = []
        for row in pool:
            if row['user_id'] not in people and len(group_rows) < 20:
                people.add(row['user_id'])
                group_rows.append(row)
        if len(group_rows) < 20:
            used = {r['id'] for r in group_rows}
            group_rows.extend([r for r in pool if r['id'] not in used][:20-len(group_rows)])
        assert len(group_rows) == 20
        for row in group_rows:
            picked.append(row['id'])
            evaluation_only[row['id']] = group
    users = json.loads(MEGA.read_text(encoding='utf-8'))['users']
    assert len(users) == 100 and len({u['id'] for u in users}) == 100
    assert all(len(u['history']) == 60 for u in users)
    mega_ids = sorted(u['id'] for u in users)
    rng.shuffle(mega_ids)
    manifest = {
        'seed': SEED,
        'source_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in (FINGER, SUPPORT, MEGA)},
        'fingertip': {'pilot_ids': sorted(picked), 'remaining_ids': sorted(ids - set(picked))},
        'mega': {'pilot_ids': sorted(mega_ids[:30]), 'remaining_ids': sorted(mega_ids[30:])},
    }
    return manifest, {'finger_pilot_strata_eval_only': evaluation_only,
                      'finger_population_counts': {k: len(v) for k, v in pools.items()}}


if __name__ == '__main__':
    manifest, strata = freeze()
    for name, obj in [('pilot_ids.json', manifest), ('strata_eval_only.json', strata)]:
        path = HERE / name
        text = json.dumps(obj, ensure_ascii=False, indent=2) + '\n'
        if path.exists() and path.read_text(encoding='utf-8') != text:
            raise RuntimeError(f'Frozen manifest changed: {path}; create a new version explicitly')
        if not path.exists():
            path.write_text(text, encoding='utf-8')
    print('FingerTip 60 + 240; Mega 30 + 70; no model calls')
