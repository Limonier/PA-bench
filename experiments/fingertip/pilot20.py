"""Frozen twenty-track recovery trial: O-Mem profiles, then Mem0 facts."""
import argparse
from collections import Counter
import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/fingertip-memory-profile20-nex26-20261127'
SUBSET=ROOT/'data/fingertip_memory_profile20_20261127.json'
SEED=2026112720
LIMIT=20
_last_failure_report=0
sys.path.insert(0,str(ROOT/'scripts'))
from failure_report import build_report


def write(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)


def summarize(method):
    global _last_failure_report
    folder=OUT/method
    attempts=[]
    if (folder/'predictions.jsonl').exists():
        for s in (folder/'predictions.jsonl').read_text(encoding='utf8').splitlines():
            try:attempts.append(json.loads(s))
            except ValueError:pass  # The runner may still be appending its final line.
    latest={r['id']:r for r in attempts}
    snapshots=list((folder/'preparation-snapshots').glob('*.json'))
    profiles=[json.loads(p.read_text(encoding='utf8')) for p in (folder/'memory').glob('*/*/profile-ready.json')]
    calls=[c for row in attempts for c in row.get('calls',[])]
    failures=[dict(id=r['id'],attempt=r.get('attempt'),stage=c.get('stage'),
                   status=c.get('status'),seconds=c.get('seconds'),diagnostic=c.get('diagnostic'))
              for r in attempts for c in r.get('calls',[]) if c.get('status') not in ('complete','cached')]
    report=dict(method=method,expected=LIMIT,attempts=len(attempts),finished_tracks=len(latest),
        answers_complete=sum(r['status']=='complete' for r in latest.values()),
        inherited_tracks=sum(bool(r.get('inherited_from')) for r in latest.values()),
        preparation_ready_tracks=len(snapshots),
        profile_ready_tracks=len({p.parent.parent.name for p in (folder/'memory').glob('*/*/profile-ready.json')}),
        nonempty_profile_artifacts=sum(p['attribute_groups']>0 and p['preference_groups']>0 for p in profiles),
        latest_statuses=dict(Counter(r['status'] for r in latest.values())),
        failed_calls=failures,answer_failed_calls=sum(f['stage']=='answer' for f in failures),
        pending=[dict(id=r['id'],status=r['status'],stage=r.get('failure_stage')) for r in latest.values() if r['status']!='complete'],
        rows=[{k:r.get(k) for k in ('id','status','attempt','preparation_wall_seconds','preparation_reused',
                                  'additional_prompt_tokens_reference','failure_stage','stage_seconds')} for r in latest.values()])
    write(OUT/(method+'-observation.json'),report)
    if time.monotonic()-_last_failure_report>=30:
        build_report(OUT,LIMIT)
        _last_failure_report=time.monotonic()
    return report


def freeze():
    from runtime import configure
    configure()
    from run_memory_pairing import cases
    parent=ROOT/'data/fingertip_raw_300_nex26_random_20261127.json'
    candidates=list(cases('fingertip',parent))
    random.Random(SEED).shuffle(candidates)
    selected=[];users=set()
    for case in candidates:
        if case['user_id'] not in users:
            selected.append(case['id']);users.add(case['user_id'])
        if len(selected)==20:break
    assert len(selected)==20
    original=json.loads(parent.read_text(encoding='utf8'))
    manifest=dict(version=1,parent_manifest=original['parent_manifest'],parent_sha256=original['parent_sha256'],
        sampling_parent=str(parent.relative_to(ROOT)),sampling_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        seed=SEED,fingertip=dict(sampling='Seeded twenty tracks from B300; one per distinct user; identical methods',
                               allow_repeated_users=False,ids=selected))
    if SUBSET.exists():assert json.loads(SUBSET.read_text(encoding='utf8'))==manifest
    else:write(SUBSET,manifest)


def worker(continuous=False, methods=('omem','mem0')):
    for method in methods:
        folder=OUT/method
        if folder.exists() and summarize(method)['answers_complete']==LIMIT:
            continue
        args=[sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'run.py'),
              '--method',method,'--subset',str(SUBSET),'--limit',str(LIMIT),'--api-concurrency','10',
              '--track-workers','10','--network-policy','resilient','--omem-evidence','profile',
              '--output',str(folder)]
        if folder.exists():args.append('--resume')
        if continuous:args+=['--retry-until-complete','--upgrade-recovery']
        write(OUT/'status.json',dict(status='running',method=method,updated=time.time(),
                                   methods=['omem','mem0'],selected_methods=list(methods),limit=LIMIT,api_concurrency=10,track_workers=10))
        with (OUT/(method+'.log')).open('a',encoding='utf8') as log:
            child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                observed=summarize(method)
                if observed['answers_complete']==LIMIT and (folder/'recovery-summary.json').exists():
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.terminate();child.wait(timeout=10)
                        write(OUT/(method+'-shutdown-cleanup.json'),dict(
                            reason='All answers persisted, but interpreter did not exit within 30 seconds',
                            pid=child.pid,time=time.time()))
                    break
                time.sleep(5)
            report=summarize(method)
            if child.returncode and report['answers_complete']!=LIMIT:
                write(OUT/'status.json',dict(status='runner_error',method=method,exit_code=child.returncode,updated=time.time()))
                raise SystemExit(child.returncode)
    reports=[summarize(m) for m in ('omem','mem0')]
    all_complete=all(r['answers_complete']==LIMIT for r in reports)
    selected_complete=all(r['answers_complete']==LIMIT for r in reports if r['method'] in methods)
    write(OUT/'status.json',dict(status='complete' if all_complete else 'selected_methods_complete' if selected_complete else 'complete_with_failures',
        updated=time.time(),methods=['omem','mem0'],selected_methods=list(methods),total=2*LIMIT,valid=sum(r['answers_complete'] for r in reports)))
    build_report(OUT,LIMIT)
    if continuous and all(r['answers_complete']==LIMIT for r in reports):
        env=dict(os.environ,PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_RESILIENT='1',
                 FINGERTIP_EVAL_BASE=str(OUT),FINGERTIP_EVAL_SUBSET=str(SUBSET))
        with (OUT/'answer-scoring.log').open('a',encoding='utf8') as log:
            subprocess.run([sys.executable,'-E','-X','utf8','-B',str(Path(__file__).parent/'score20.py')],
                           cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--foreground',action='store_true')
    parser.add_argument('--resume-until-complete',action='store_true')
    parser.add_argument('--only-method',choices=('omem','mem0'))
    args=parser.parse_args()
    if args.freeze:freeze();print('Frozen twenty tracks across twenty users');return
    if args.worker:worker();return
    if not args.launch:parser.error('Choose --freeze, --launch or --worker')
    if OUT.exists() and not args.resume_until_complete and not (args.foreground and not (OUT/'status.json').exists() and not (OUT/'omem').exists()):
        raise SystemExit('Output already exists; inspect before launching')
    assert SUBSET.exists()
    key=getpass.getpass('Authorized Nex2.6 credential (hidden): ').strip()
    if len(key)<16:raise SystemExit('Credential unavailable')
    OUT.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',PA_BENCH_ALT_KEY=key,
             PA_BENCH_REUSE_HTTPS='1',PYTHONUTF8='1')
    del key
    if args.resume_until_complete:
        protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))
        protocol.update(retry_until_complete=True,retry_policy_updated=time.time())
        write(OUT/'protocol.json',protocol)
    else:write(OUT/'protocol.json',dict(model='Nex-N2.6-W8A8',effort='none',limit=LIMIT,
        methods=['omem','mem0'],api_concurrency=10,track_workers=10,seed=SEED,
        history=20,omem_input='raw20 plus full native attribute/preference profiles; no recalled raw context',
        mem0_input='raw20 plus native retrieved facts',profile_refresh='unchanged; episodic-memory coverage',
        token_cap=None,network_policy='resilient',subset_sha256=hashlib.sha256(SUBSET.read_bytes()).hexdigest(),
        scoring='Not started; this run observes preparation and generation reliability'))
    if args.foreground:
        os.environ.update({k:env[k] for k in ('PA_BENCH_ALT_MODEL','PA_BENCH_ALT_KEY','PA_BENCH_REUSE_HTTPS','PYTHONUTF8')})
        env.pop('PA_BENCH_ALT_KEY',None)
        launch=dict(pid=os.getpid(),started=time.time(),mode='persistent-session')
        with (OUT/'launcher-history.jsonl').open('a',encoding='utf8') as history:
            history.write(json.dumps(launch)+'\n')
        write(OUT/'launcher.json',launch)
        print(f'PROFILE{LIMIT}_RUNNING',os.getpid(),flush=True)
        sleep_guard=False
        if os.name=='nt':
            import ctypes
            sleep_guard=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            write(OUT/'sleep-guard.json',dict(automatic_idle_sleep_inhibited=sleep_guard,manual_sleep_not_prevented=True,updated=time.time()))
        try:worker(args.resume_until_complete,(args.only_method,) if args.only_method else ('omem','mem0'))
        finally:
            if sleep_guard:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        return
    with (OUT/'launcher.log').open('a',encoding='utf8') as log:
        child=subprocess.Popen([sys.executable,'-E','-X','utf8','-B',str(Path(__file__).resolve()),'--worker'],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
    env.pop('PA_BENCH_ALT_KEY',None)
    write(OUT/'launcher.json',dict(pid=child.pid,started=time.time()))
    print('PROFILE20_STARTED',child.pid,flush=True)


if __name__=='__main__':main()
