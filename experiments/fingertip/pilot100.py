"""Extend the completed twenty-track trial to 100 tracks and 80 users."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

import pilot20 as queue

ROOT=queue.ROOT
SOURCE=ROOT/'results/fingertip-memory-profile20-nex26-20261127'
queue.OUT=ROOT/'results/fingertip-memory-profile100-nex26-20261128'
queue.SUBSET=ROOT/'data/fingertip_memory_profile100_20261128.json'
queue.SEED=20261128100
queue.LIMIT=100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    from runtime import configure
    configure()
    from run_memory_pairing import cases
    from network_recovery import POLICY
    parent=ROOT/'data/fingertip_raw_300_nex26_random_20261127.json'
    old=ROOT/'data/fingertip_memory_profile20_20261127.json'
    initial=json.loads(old.read_text(encoding='utf8'))['fingertip']['ids']
    candidates=list(cases('fingertip',parent))
    lookup={c['id']:c for c in candidates}
    selected=list(initial);users={lookup[i]['user_id'] for i in selected}
    random.Random(queue.SEED).shuffle(candidates)
    for case in candidates:
        if case['user_id'] not in users:
            selected.append(case['id']);users.add(case['user_id'])
    for case in candidates:
        if len(selected)==100:break
        if case['id'] not in selected:selected.append(case['id'])
    assert len(selected)==len(set(selected))==100 and len(users)==80
    original=json.loads(parent.read_text(encoding='utf8'))
    manifest=dict(version=1,parent_manifest=original['parent_manifest'],parent_sha256=original['parent_sha256'],
        sampling_parent=str(parent.relative_to(ROOT)),sampling_parent_sha256=sha(parent),
        seed=queue.SEED,inherited_manifest=str(old.relative_to(ROOT)),inherited_manifest_sha256=sha(old),
        fingertip=dict(sampling='Keep prior20; cover remaining60 users; draw20 further distinct tracks from B300',
                       allow_repeated_users=True,ids=selected))
    if queue.SUBSET.exists():assert json.loads(queue.SUBSET.read_text(encoding='utf8'))==manifest
    else:queue.write(queue.SUBSET,manifest)
    if queue.OUT.exists():raise RuntimeError('Output exists; inspect instead of importing twice')
    queue.OUT.mkdir(parents=True)
    for method in ('omem','mem0'):
        src=SOURCE/method;dst=queue.OUT/method;dst.mkdir()
        rows={r['id']:r for s in (src/'predictions.jsonl').read_text(encoding='utf8').splitlines() if s.strip() for r in [json.loads(s)]}
        assert set(rows)==set(initial) and all(r['status']=='complete' for r in rows.values())
        inherited=[]
        for key in initial:
            row=dict(rows[key],inherited_from=str(src/'predictions.jsonl'),inherited_source_sha256=sha(src/'predictions.jsonl'))
            assert row['history_ids']==lookup[key]['history_ids']
            inherited.append(row)
        (dst/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in inherited),encoding='utf8')
        for name in ('preparation-snapshots',):
            shutil.copytree(src/name,dst/name)
        for marker in (src/'memory').glob('*/*/profile-ready.json'):
            dest=dst/'memory'/marker.parent.parent.name/'inherited-profile20'/marker.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(marker,dest)
        if (src/'sr1-items.jsonl').exists():shutil.copyfile(src/'sr1-items.jsonl',dst/'sr1-items.jsonl')
        cfg=json.loads((Path(__file__).parent/'config.json').read_text(encoding='utf8'))
        cfg.update(subset=str(queue.SUBSET.resolve()),max_api_concurrency=10,track_workers=10,
            omem_evidence='profile',network_recovery=dict(POLICY,max_track_attempts=None,max_track_active_seconds=None,deferred_cooldowns=[30,120]),
            method=method,optimization='prefetch',limit=100,subset_sha256=sha(queue.SUBSET),
            optimizer_sha256=sha(Path(__file__).parent/'preparation.py'),adapter_sha256=sha(ROOT/'digital_twin_methods/methods.py'),
            recovery_sha256=sha(ROOT/'scripts/network_recovery.py'),transport_sha256=sha(ROOT/'scripts/timed_nex.py'))
        queue.write(dst/'experiment.json',cfg)
    protocol=json.loads((SOURCE/'protocol.json').read_text(encoding='utf8'))
    protocol.update(limit=100,seed=queue.SEED,users=80,inherited_tracks_per_method=20,new_tracks_per_method=80,
        inherited_from=str(SOURCE),subset_sha256=sha(queue.SUBSET),retry_until_complete=True,
        scoring='After generation: Qwen3.8-27B none plus same-track raw baseline; retain existing20 judge labels')
    queue.write(queue.OUT/'protocol.json',protocol)
    queue.write(queue.OUT/'status.json',dict(status='ready',limit=100,methods=['omem','mem0'],inherited_valid=40,total=200))
    print('Frozen 100 tracks / 80 users; imported 20 successful tracks per method; 80 new per method',flush=True)


if __name__=='__main__':
    if '--freeze' in sys.argv:freeze()
    else:queue.main()
