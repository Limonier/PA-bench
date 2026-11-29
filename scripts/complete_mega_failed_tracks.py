"""User-authorized completion of the eight remaining Native60 tracks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from run_mega_cost_pilot import trial

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/mega-three-baselines-nex26-none-20261127'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    original = BASE / 'combined-100u'
    records = [json.loads(l) for l in (original/'results.jsonl').read_text(encoding='utf8').splitlines()]
    baseline = {(r['method'], r['id']): r for r in records}
    targets = {k for k, r in baseline.items() if r['status'] != 'complete'}
    expected = {('empty', 'pid_'+i) for i in ['1002','1427','435','432','640','274']}
    expected |= {('bm25', 'pid_'+i) for i in ['638','927']}
    assert len(baseline) == 300 and targets == expected
    manifest = ROOT/'isolated_abcd/mega_three_baselines_combined_100x60_20261127.json'
    users = {u['id']: u for u in json.loads(manifest.read_text(encoding='utf8'))['users']}
    assert len(users) == 100 and all(len(users[i]['history']) == 60 for _, i in targets)
    if args.check:
        print('Verified exactly 6 Empty + 2 BM25 targets; 292 valid predictions preserved')
        return
    assert os.environ.get('PA_BENCH_ALT_MODEL') == 'Nex-N2.6-W8A8'
    out = BASE/'completion-8-tracks'
    out.mkdir(parents=True, exist_ok=True)
    latest = {}
    if (out/'results.jsonl').exists():
        for line in (out/'results.jsonl').read_text(encoding='utf8').splitlines():
            r = json.loads(line); latest[r['method'],r['id']] = r
    lock = Lock()
    def worker(key):
        method, pid = key; user = users[pid]
        if latest.get(key, {}).get('status') == 'complete':
            return
        while True:
            attempts = [int(p.name.split('-')[-1]) for p in (out/method/user['user_id']).glob('attempt-*') if p.is_dir()]
            attempt = max([2, *attempts])+1
            r = trial(out, user, method, attempt, 8)
            with lock:
                latest[key] = r
                (out/'status.json').write_text(json.dumps({'status':'running','expected':8,
                    'complete':sum(v['status']=='complete' for v in latest.values()),
                    'updated':time.time()}), encoding='utf8')
            if r['status'] == 'complete':
                return
            if any(c.get('diagnostic', {}).get('evidence', {}).get('http_status') in (401,403) for c in r['calls']):
                raise RuntimeError('Credential rejected; stop this completion worker')
            time.sleep(30)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, sorted(targets)))
    assert set(latest) == targets and all(r['status']=='complete' for r in latest.values())
    revised = BASE/'combined-100u-after-completion'
    revised.mkdir(parents=True, exist_ok=True)
    extra = [dict(json.loads(l), source_batch='authorized_completion',
        source_results=str((out/'results.jsonl').relative_to(ROOT)))
        for l in (out/'results.jsonl').read_text(encoding='utf8').splitlines()]
    merged = records+extra
    final = {(r['method'],r['id']):r for r in merged}
    assert len(final)==300 and all(r['status']=='complete' for r in final.values())
    assert all(final[k]['answer']==r['answer'] for k,r in baseline.items() if k not in targets)
    cfg=json.loads((original/'config.json').read_text(encoding='utf8'))
    cfg.update(authorized_extension='2026-11-27: repeat only the remaining eight failures until complete',
        retry_limit_for_extension=None, preserved_valid_tracks=292)
    (revised/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    (revised/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in merged),encoding='utf8')
    score_env=dict(os.environ,PYTHONUTF8='1',PYTHONPATH=os.pathsep.join([
        str(ROOT/'.mega-venv/Lib/site-packages'),str(ROOT/'digital_twin_methods/.deps')]))
    with (revised/'scoring.log').open('a',encoding='utf8') as log:
        subprocess.run([str(ROOT/'.mega-venv/Scripts/python.exe'),'-X','utf8','-B',
            str(ROOT/'scripts/score_mega_method_native60.py'),'--manifest',str(manifest),
            '--output',str(revised),'--methods','empty','direct','bm25'],
            cwd=ROOT,env=score_env,stdout=log,stderr=subprocess.STDOUT,check=True)
    scores=json.loads((revised/'scoring/paired_summary.json').read_text(encoding='utf8'))
    assert all(r['users_complete']==100 and r['official_exit_code']==0 for r in scores.values())
    (out/'status.json').write_text(json.dumps({'status':'complete','complete':8,'expected':8,
        'final_tracks':300,'updated':time.time()}),encoding='utf8')
    print('EIGHT_TRACK_COMPLETION_AND_SCORING_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
