"""Extend the frozen baseline pool, preserving all successful 100-track answers."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/fingertip-memory-profile300-nex26-20261130'
SOURCE = ROOT / 'results/fingertip-memory-profile100-nex26-20261128'
SUBSET = ROOT / 'data/fingertip_raw_300_nex26_random_20261127.json'
PYTHON = ROOT / '.fingertip-venv/Scripts/python.exe'

def write(path, value):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    try:
        for attempt in range(10):
            try:
                tmp.replace(path)
                return True
            except PermissionError:
                if attempt == 9:
                    # Heartbeat contention must not orphan an active model worker.
                    if path.name in ('status.json','watchdog-status.json'):
                        print('Status write temporarily unavailable:', path.name, flush=True)
                        return False
                    raise
                time.sleep(min(.05 * 2**attempt, .5))
    finally:
        tmp.unlink(missing_ok=True)

def latest(path):
    lines=path.read_text(encoding='utf8').splitlines()
    result={}
    for index,line in enumerate(lines):
        if not line.strip():continue
        try:r=json.loads(line)
        except ValueError:
            if index==len(lines)-1:break  # A worker may still be appending this line.
            raise
        result[r['id']]=r
    return result

def prepare():
    assert not OUT.exists(), 'Inspect existing experiment instead of importing twice'
    ids = json.loads(SUBSET.read_text(encoding='utf8'))['fingertip']['ids']
    assert len(ids) == len(set(ids)) == 300
    OUT.mkdir()
    for method, expected in [('omem',98), ('mem0',100)]:
        source = SOURCE / method
        rows = latest(source/'predictions.jsonl')
        good = [dict(r, inherited_from=str(source/'predictions.jsonl')) for r in rows.values() if r['status']=='complete']
        assert len(good)==expected and {r['id'] for r in good} <= set(ids)
        dst=OUT/method;dst.mkdir()
        (dst/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in good),encoding='utf8')
        cfg=json.loads((source/'experiment.json').read_text(encoding='utf8'))
        for key, file in [('optimizer_sha256','experiments/fingertip/preparation.py'),('adapter_sha256','digital_twin_methods/methods.py'),('transport_sha256','scripts/timed_nex.py'),('recovery_sha256','scripts/network_recovery.py')]:
            assert cfg[key]==hashlib.sha256((ROOT/file).read_bytes()).hexdigest(), key
        cfg.update(subset=str(SUBSET.resolve()),limit=300,subset_sha256=hashlib.sha256(SUBSET.read_bytes()).hexdigest())
        write(dst/'experiment.json',cfg)
        for name in ('sr1-items.jsonl',):
            if (source/name).exists():shutil.copyfile(source/name,dst/name)
        for name in ('preparation-snapshots','preparation-cache','preparation-planner-cache'):
            if (source/name).exists():shutil.copytree(source/name,dst/name)
    write(OUT/'protocol.json',dict(expected_per_method=300,source=str(SOURCE),subset=str(SUBSET),
          inherited_valid={'omem':98,'mem0':100},new_required={'omem':202,'mem0':200},
          generation='Nex-N2.6-W8A8 none',judge='Qwen3.8-27B none',history=20,screenshots=0,
          omem_evidence='profile',memory_token_cap=None,retry_until_complete=True,
          authorization='User explicitly confirmed experiment and endpoint submission in chat',created=time.time()))
    write(OUT/'status.json',dict(status='ready',valid=198,expected=600))
    print('Prepared: 198 successful answers retained, 402 required.',flush=True)

def run():
    assert OUT.exists()
    marker=OUT/'launcher.json'
    assert not marker.exists() or '--resume' in sys.argv, 'Launcher exists; inspect process before any restart'
    write(marker,dict(pid=os.getpid(),started=time.time()))
    # Keys remain in process memory and child environments, never in command arguments or logs.
    text=(ROOT/'LLM_used.md').read_text(encoding='utf8')
    keys=re.findall(r'export\s+INF_API_KEY\s*=\s*"([^"]+)"',text)
    assert len(keys)>=2
    env=dict(os.environ,PA_BENCH_ALT_MODEL='Nex-N2.6-W8A8',PA_BENCH_ALT_KEY=keys[0],PA_BENCH_REUSE_HTTPS='1',PYTHONUTF8='1')
    guard=False
    if os.name=='nt':
        import ctypes
        guard=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        # User requested Mem0 first; watchdog resumes retain this order.
        for method in ('mem0','omem'):
            args=[str(PYTHON),'-E','-X','utf8','-B','-u',str(ROOT/'experiments/fingertip/run.py'),
                  '--method',method,'--subset',str(SUBSET),'--limit','300','--api-concurrency','10',
                  '--track-workers','10','--network-policy','resilient','--omem-evidence','profile',
                  '--optimization','prefetch','--resume','--retry-until-complete','--output',str(OUT/method)]
            with (OUT/(method+'.log')).open('a',encoding='utf8') as log:
                child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    counts={m:sum(r['status']=='complete' for r in latest(OUT/m/'predictions.jsonl').values()) for m in ('omem','mem0')}
                    write(OUT/'status.json',dict(status='generating',method=method,pid=child.pid,valid=counts,expected=600,updated=time.time()))
                    time.sleep(10)
                if child.returncode:raise RuntimeError(f'{method} exited {child.returncode}; inspect log')
        env.update(PA_BENCH_ALT_MODEL='Qwen3.8-27B',PA_BENCH_ALT_KEY=keys[1],FINGERTIP_EVAL_BASE=str(OUT),FINGERTIP_EVAL_SUBSET=str(SUBSET))
        with (OUT/'scoring.log').open('a',encoding='utf8') as log:
            child=subprocess.Popen([str(PYTHON),'-E','-X','utf8','-B','-u',str(ROOT/'experiments/fingertip/score20.py'),'--output',str(OUT),'--subset',str(SUBSET)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                write(OUT/'status.json',dict(status='scoring',pid=child.pid,updated=time.time()))
                time.sleep(10)
            if child.returncode:raise RuntimeError(f'Scoring exited {child.returncode}; inspect log')
        counts={m:sum(r['status']=='complete' for r in latest(OUT/m/'predictions.jsonl').values()) for m in ('omem','mem0')}
        write(OUT/'status.json',dict(status='complete' if all(n==300 for n in counts.values()) else 'complete_with_failures',valid=counts,expected=600,updated=time.time()))
    except Exception as exc:
        write(OUT/'status.json',dict(status='needs_attention',error=type(exc).__name__,detail=str(exc),updated=time.time()))
        raise
    finally:
        if guard:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    elif '--run' in sys.argv:
        import msvcrt
        with (OUT/'runner.lock').open('a+b') as lock:
            lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            run()
    else:raise SystemExit('Choose --prepare or --run explicitly')
