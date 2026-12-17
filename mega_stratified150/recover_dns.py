"""Wait for the initial queue; retry network errors and give 60s output stalls one 300s attempt."""
import getpass
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed

from run import HERE, OUT, RUN_ID, METHODS, Encoder, dns_failed, network_failed, retryable_failed, save, job, score, IDLE_SECONDS
from package_results import package


def path_for(method,t):
    return OUT/'predictions'/method/(t['id']+'.json')


def pending(data, methods=METHODS):
    return [(m,t) for m in methods for t in data['targets'] if retryable_failed(path_for(m,t))]


def status(stage,**values):
    save(OUT/'dns_recovery_status.json',dict(stage=stage,updated=time.time(),**values))

def remaining_counts(items):
    network=sum(network_failed(path_for(m,t)) for m,t in items)
    dns=sum(dns_failed(path_for(m,t)) for m,t in items)
    return dict(pending_network=network,pending_dns=dns,pending_60s_timeout=len(items)-network)


def main():
    if RUN_ID!='mega150-qwen-v2':raise ValueError('select mega150-qwen-v2')
    if IDLE_SECONDS!=300:raise ValueError('recovery requires MEGA150_IDLE_SECONDS=300')
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    if not os.environ.get('MEGA150_KEY'):
        os.environ['MEGA150_KEY']=getpass.getpass('Nex credential (hidden): ')
    if not os.environ.get('MEGA150_QWEN_KEY'):
        os.environ['MEGA150_QWEN_KEY']=getpass.getpass('Qwen credential (hidden): ')
    # All initial tasks must have a terminal record. The running first-pass
    # queue and its packaging watcher are allowed to finish without interference.
    while True:
        count=sum(path_for(m,t).exists() for m in METHODS for t in data['targets'])
        status('waiting_initial_pass',initial_terminal=count,expected=750,recovery_idle_seconds=IDLE_SECONDS)
        if count==750:break
        time.sleep(20)
    time.sleep(25)
    encoder=Encoder()
    cached={}
    round_no=max((int(p.name.split('-')[-1]) for p in (OUT/'dns_attempts').glob('round-*')),default=0)
    try:
        while True:
            memory_methods=('mem0','omem')
            baseline_methods=('empty','raw','bm25')
            items=pending(data,memory_methods)
            phase='memory' if items else 'baselines'
            active_methods=memory_methods if items else baseline_methods
            if not items:items=pending(data,baseline_methods)
            if not items:break
            round_no+=1
            counts=remaining_counts(items)
            status('retrying',round=round_no,priority=phase,active_methods=active_methods,recovery_idle_seconds=IDLE_SECONDS,**counts)
            jobs=defaultdict(list)
            for m,t in items:
                p=path_for(m,t)
                original=json.loads(p.read_text(encoding='utf8'))
                # Every old attempt is retained even when its latest result is replaced.
                old=OUT/'dns_attempts'/f'round-{round_no:04}'/m/p.name
                save(old,original)
                jobs[m,t['user']].append({k:v for k,v in t.items() if k not in ('gold','evidence_ids')})
            print(f'Recovery round {round_no} ({phase}): {len(items)} targets ({counts["pending_network"]} network, {counts["pending_dns"]} DNS), {len(jobs)} user/method jobs',flush=True)
            # Interleave both priority methods so neither monopolizes the pool.
            queues={m:[(m,u,ts) for (method,u),ts in jobs.items() if method==m] for m in active_methods}
            ordered=[q[i] for i in range(max(map(len,queues.values()))) for q in queues.values() if i<len(q)]
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures=[pool.submit(job,m,u,ts,data['histories'][u],encoder,True) for m,u,ts in ordered]
                for done,f in enumerate(as_completed(futures),1):
                    f.result()
                    if done==len(futures) or done%5==0:
                        remaining=pending(data,active_methods)
                        status('retrying',round=round_no,priority=phase,active_methods=active_methods,
                               completed_jobs=done,total_jobs=len(futures),recovery_idle_seconds=IDLE_SECONDS,
                               **remaining_counts(remaining))
            score(data['targets'])
            package(data,encoder,cached)
            remaining=pending(data,active_methods)
            status('round_complete',round=round_no,priority=phase,active_methods=active_methods,attempted=len(items),**remaining_counts(remaining))
            if remaining:
                time.sleep(min(300,20*2**min(round_no,4)))
        score(data['targets'])
        package(data,encoder,cached)
        failed=[(m,t['id'],json.loads(path_for(m,t).read_text(encoding='utf8')).get('error')) for m in METHODS for t in data['targets']
                if json.loads(path_for(m,t).read_text(encoding='utf8')).get('status')!='complete']
        status('complete',rounds=round_no,pending_network=0,pending_dns=0,remaining_non_dns_failures=len(failed),non_dns_failures=failed)
        print(f'Network recovery complete: no remaining retryable network failures; {len(failed)} other failures',flush=True)
    finally:
        encoder.close()


if __name__=='__main__':main()
