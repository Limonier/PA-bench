"""Run Native60 three baselines on 2+98 users, then score the merged 100."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('empty', 'direct', 'bm25')
STAGES = [
    ('pilot', 'mega_cost_pilot_2x60_v2.json',
     'mega-three-baselines-nex26-none-20261127/pilot-2u', 2),
    ('remaining', 'mega_three_baselines_remaining_98x60_20261127.json',
     'mega-three-baselines-nex26-none-20261127/remaining-98u', 98),
]
COMBINED_MANIFEST = 'mega_three_baselines_combined_100x60_20261127.json'


def main():
    if os.environ.get('PA_BENCH_ALT_MODEL') != 'Nex-N2.6-W8A8':
        raise ValueError('This queue requires Nex2.6 none')
    score_python = ROOT / '.mega-venv/Scripts/python.exe'
    score_env = dict(os.environ, PYTHONPATH=os.pathsep.join([
        str(ROOT / '.mega-venv/Lib/site-packages'),
        str(ROOT / 'digital_twin_methods/.deps')]), PYTHONUTF8='1')
    for stage, filename, dirname, n in STAGES:
        manifest = ROOT / 'isolated_abcd' / filename
        users = json.loads(manifest.read_text(encoding='utf8'))['users']
        assert len(users) == n and all(len(u['history']) == 60 for u in users)
        expected = {(m, u['id']) for m in METHODS for u in users}
        out = ROOT / 'results' / dirname
        out.mkdir(parents=True, exist_ok=True)
        print('BEGIN', stage, 'expected', len(expected), flush=True)
        with (out / 'run.log').open('a', encoding='utf8') as log:
            subprocess.run([sys.executable, '-X', 'utf8', '-B',
                str(ROOT / 'scripts/run_mega_cost_pilot.py'), '--manifest', str(manifest),
                '--output', str(out), '--workers', '10', '--methods', *METHODS],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        latest = {}
        for line in (out / 'results.jsonl').read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            latest[row['method'], row['id']] = row
        valid = {key for key, row in latest.items() if row['status'] == 'complete'}
        if stage == 'pilot' and valid != expected:
            raise RuntimeError(f'{stage}: {len(valid & expected)}/{len(expected)} valid; expansion blocked')
        if set(latest) != expected:
            raise RuntimeError(f'{stage}: missing or unexpected attempted user/method pairs')
        with (out / 'scoring.log').open('a', encoding='utf8') as log:
            subprocess.run([str(score_python), '-X', 'utf8', '-B',
                str(ROOT / 'scripts/score_mega_method_native60.py'), '--manifest', str(manifest),
                '--output', str(out), '--methods', *METHODS],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=score_env, check=True)
        report = json.loads((out / 'scoring/paired_summary.json').read_text(encoding='utf8'))
        if any(r.get('official_exit_code', 0) != 0 for r in report.values()):
            raise RuntimeError(f'{stage}: official scoring failed')
        print('END', stage, flush=True)
    # Preserve both batches and every attempt; the merged output makes no API calls.
    combined = ROOT / 'results/mega-three-baselines-nex26-none-20261127/combined-100u'
    combined.mkdir(parents=True, exist_ok=True)
    records = []
    shared_config = None
    for stage, filename, dirname, n in STAGES:
        source = ROOT / 'results' / dirname
        config = json.loads((source / 'config.json').read_text(encoding='utf8'))
        config.pop('manifest_sha256')
        if shared_config is None:
            shared_config = config
        assert config == shared_config, 'Batch protocols differ'
        for line in (source / 'results.jsonl').read_text(encoding='utf8').splitlines():
            records.append(dict(json.loads(line), source_batch=stage,
                source_results=str(source.relative_to(ROOT) / 'results.jsonl')))
    manifest = ROOT / 'isolated_abcd' / COMBINED_MANIFEST
    users = json.loads(manifest.read_text(encoding='utf8'))['users']
    expected = {(m, u['id']) for m in METHODS for u in users}
    latest = {(r['method'], r['id']): r for r in records}
    assert len(users) == 100 and len(expected) == 300
    assert set(latest) == expected
    shared_config.update(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        users=100, source_batches=[s[2] for s in STAGES])
    (combined / 'config.json').write_text(json.dumps(shared_config, indent=2), encoding='utf8')
    (combined / 'results.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf8')
    with (combined / 'scoring.log').open('a', encoding='utf8') as log:
        subprocess.run([str(score_python), '-X', 'utf8', '-B',
            str(ROOT / 'scripts/score_mega_method_native60.py'), '--manifest', str(manifest),
            '--output', str(combined), '--methods', *METHODS], cwd=ROOT,
            stdout=log, stderr=subprocess.STDOUT, env=score_env, check=True)
    report = json.loads((combined / 'scoring/paired_summary.json').read_text(encoding='utf8'))
    assert all(r['users_expected'] == 100 and r.get('official_exit_code') == 0 for r in report.values())
    print('MEGA_THREE_BASELINES_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
