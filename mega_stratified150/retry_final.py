"""One additional pass over all currently failed tracks; reuse saved memories."""
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed

from run import HERE,OUT,Encoder,job,score,save,parse_option
from package_results import package
from recover_dns import main as recover_network, path_for, status

def main():
    data=json.loads((HERE/'dataset.json').read_text(encoding='utf8'))
    launch=os.environ['MEGA150_LAUNCH_ID']
    encoder=Encoder()
    cache={}
    try:
        for phase,methods in [('memory',('mem0','omem')),('baselines',('empty','raw','bm25'))]:
            jobs=defaultdict(list)
            for m in methods:
                for t in data['targets']:
                    p=path_for(m,t)
                    old=json.loads(p.read_text(encoding='utf8'))
                    if old['status']!='failed':continue
                    save(OUT/'final_attempts'/launch/m/p.name,old)
                    if old.get('error')=='ValueError' and old.get('stage','answer')=='answer' and old.get('answer'):
                        try:
                            prediction=parse_option(old['answer'],t['question']['options'])
                        except ValueError:
                            pass
                        else:
                            recovered={k:v for k,v in old.items() if k not in ('error','detail')}
                            recovered.update(status='complete',prediction=prediction,recovered_by='exact_option_label_and_index')
                            save(p,recovered)
                            print(f'{m} {t["id"]} recovered from exact saved option',flush=True)
                            continue
                    jobs[m,t['user']].append({k:v for k,v in t.items() if k not in ('gold','evidence_ids')})
            if not jobs:continue
            queues={m:[(m,u,ts) for (method,u),ts in jobs.items() if method==m] for m in methods}
            ordered=[q[i] for i in range(max(map(len,queues.values()))) for q in queues.values() if i<len(q)]
            planned=sum(len(ts) for ts in jobs.values())
            print(f'Final retry ({phase}): {planned} tracks, {len(jobs)} user/method jobs',flush=True)
            status('retrying_final',priority=phase,active_methods=methods,planned_tracks=planned,
                   completed_jobs=0,total_jobs=len(jobs),recovery_idle_seconds=300)
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures=[pool.submit(job,m,u,ts,data['histories'][u],encoder,False,True) for m,u,ts in ordered]
                for done,f in enumerate(as_completed(futures),1):
                    f.result()
                    if done%5==0 or done==len(futures):
                        status('retrying_final',priority=phase,active_methods=methods,planned_tracks=planned,
                               completed_jobs=done,total_jobs=len(futures),recovery_idle_seconds=300)
                        score(data['targets'])
                        package(data,encoder,cache)
    finally:
        encoder.close()
    # Any new network failures are subject to the existing continuing-retry rule.
    recover_network()

if __name__=='__main__':main()
