"""Check inputs or run the two-method preparation/answer pipeline explicitly."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from threading import BoundedSemaphore, Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from runtime import ROOT, configure

configure()
from preparation import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--doctor', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--method', choices=('mem0','omem','gpg'))
    parser.add_argument('--optimization', choices=('sequential','prefetch'), default='prefetch')
    parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--subset', type=Path)
    parser.add_argument('--api-concurrency', type=int, default=10)
    parser.add_argument('--track-workers', type=int, default=1)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--network-policy', choices=('resilient','legacy'), default='resilient')
    parser.add_argument('--omem-evidence', choices=('native','profile'), default='native')
    parser.add_argument('--retry-until-complete', action='store_true')
    parser.add_argument('--retry-incomplete', action='store_true')
    parser.add_argument('--upgrade-recovery', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).parent/'config.json').read_text(encoding='utf8'))
    methods = tuple(cfg['methods']) + ('gpg',)
    if args.subset:cfg['subset']=str(args.subset.resolve())
    assert 1<=args.api_concurrency<=10 and 1<=args.track_workers<=10
    # GPG performs two whole-history calls; there is no per-event extraction to prefetch.
    if args.method == 'gpg':
        args.optimization = 'sequential'
    cfg['max_api_concurrency']=args.api_concurrency
    cfg['track_workers']=args.track_workers
    cfg['omem_evidence']=args.omem_evidence
    if args.network_policy=='resilient':
        from network_recovery import POLICY
        cfg['network_recovery']=dict(POLICY,max_track_attempts=None if args.retry_until_complete else 3,max_track_active_seconds=None if args.retry_until_complete else 1800,
                                     deferred_cooldowns=[30,120])
    if args.doctor:
        for name in ('torch','sentence_transformers','numpy','openai','qdrant_client','aiofiles','fuzzywuzzy'):
            spec = importlib.util.find_spec(name)
            print(name, spec.origin if spec else 'MISSING')
        return
    from run_memory_pairing import cases, backend_for, predict
    import run_memory_pairing as pairing
    from answer_inputs import prompt_for
    # Process-local override; legacy scripts and the active raw baseline are untouched.
    pairing.prompt_for = prompt_for
    work = list(cases('fingertip', ROOT/cfg['subset']))
    subset=json.loads((ROOT/cfg['subset']).read_text(encoding='utf8'))
    assert len(work)==len(subset['fingertip']['ids']) and all(len(c['history'])==20 for c in work)
    if args.check:
        print('Inputs verified:',len(work),'tracks; raw20 plus measured uncapped memory; methods:',','.join(methods))
        return
    if args.score:
        if not args.output:
            parser.error('--score requires an existing --output')
        from timed_nex import load_key
        from run_memory_pairing import score, sha
        from run_fingertip_b_nex26_random300 import judge
        out=args.output.resolve()
        settings=json.loads((out/'experiment.json').read_text(encoding='utf8'))
        assert settings['subset_sha256']==sha(ROOT/cfg['subset'])
        assert settings['method'] in methods
        latest={}
        for line in (out/'predictions.jsonl').read_text(encoding='utf8').splitlines():
            row=json.loads(line);latest[row['id']]=row
        assert len(latest)==settings['limit']
        if os.environ.get('PA_BENCH_ALT_MODEL')!='Qwen3.8-27B' or not os.environ.get('PA_BENCH_ALT_KEY'):
            # The generation process holds a Nex credential. Wait for the separate
            # authorized judge worker rather than silently using the rejected cache.
            marker=out/'judge-status.json'
            marker.write_text(json.dumps({'status':'waiting_for_authorized_qwen_worker'}),encoding='utf8')
            while True:
                try:
                    ready=json.loads((out/'scores.json').read_text(encoding='utf8'))
                    if ready['attempted']==settings['limit'] and ready['SR1_judged']==ready['valid_predictions']:
                        print('Authorized Qwen scoring completed',flush=True)
                        return
                except (OSError,ValueError,KeyError):pass
                time.sleep(15)
        score('fingertip',list(latest.values()),out,settings['limit'],args.api_concurrency,
            judge_classifier=judge,judge_name='Qwen3.8-27B none, uncapped')
        print('Sim1 and Qwen SR1 scores saved',flush=True)
        return
    if not args.method or not args.output or not 1<=args.limit<=300:
        parser.error('Specify --method, --output, and --limit (1..300); no implicit paid run')
    if os.getenv('PA_BENCH_ALT_MODEL') != cfg['model']:
        raise RuntimeError('Set the authorized Nex2.6 process environment before running')
    out = args.output.resolve()
    if out.exists() and not args.resume:
        raise ValueError('Use a fresh output directory; do not overwrite an experiment')
    out.mkdir(parents=True,exist_ok=True)
    os.environ['FINGERTIP_CONTEXT_SNAPSHOT_ROOT']=str(out/'preparation-snapshots')
    from run_memory_pairing import sha
    settings=dict(cfg, method=args.method,
        optimization=args.optimization, limit=args.limit,subset_sha256=sha(ROOT/cfg['subset']),
        optimizer_sha256=sha(Path(__file__).parent/'preparation.py'),
        adapter_sha256=sha(ROOT/'digital_twin_methods/methods.py'))
    if args.network_policy=='resilient':
        settings['recovery_sha256']=sha(ROOT/'scripts/network_recovery.py')
        settings['transport_sha256']=sha(ROOT/'scripts/timed_nex.py')
    if args.resume:
        previous_settings=json.loads((out/'experiment.json').read_text(encoding='utf8'))
        runtime_fields={'max_api_concurrency','track_workers'}
        if args.upgrade_recovery and previous_settings!=settings:
            network_fields={'network_recovery','recovery_sha256','transport_sha256'}|runtime_fields
            assert {k:v for k,v in previous_settings.items() if k not in network_fields}=={k:v for k,v in settings.items() if k not in network_fields}, 'Only network policy may be migrated'
            with (out/'recovery-policy-history.jsonl').open('a',encoding='utf8') as history:
                history.write(json.dumps({'updated':time.time(),'previous':previous_settings,'current':settings})+'\n')
            (out/'experiment.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
        else:
            assert {k:v for k,v in previous_settings.items() if k not in runtime_fields}=={k:v for k,v in settings.items() if k not in runtime_fields}, 'Resume protocol changed'
    else:
        (out/'experiment.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    from nex_vita_transport import chat
    os.environ['PA_BENCH_RESILIENT']='1' if args.network_policy=='resilient' else '0'
    gate = BoundedSemaphore(cfg['max_api_concurrency'])
    def request(*a, **kw):
        with gate:
            return chat(*a, **kw)
    initialization=Lock()
    def backend(method, bench, model, storage):
        if args.network_policy=='resilient':
            model.preparation_checkpoint=out/'preparation-planner-cache'/method/Path(storage).parent.name
        with initialization:
            if method=='mem0':
                import importlib
                sys.path.insert(0,str(ROOT/'digital_twin_methods/upstream/mem0'))
                module=importlib.import_module('mem0.memory.main')
                previous_dir=module.mem0_dir
                module.mem0_dir=str(Path(storage)/'telemetry')
                try:native=backend_for(method,bench,model,storage)
                finally:module.mem0_dir=previous_dir
                close=native.close
                def close_all():
                    try:close()
                    finally:native.memory._telemetry_vector_store.client.close()
                native.close=close_all
            else:native=backend_for(method, bench, model, storage)
        if method=='omem' and args.omem_evidence=='profile':
            def profile_only(query=''):
                persona=native.memory.user_persona_memory
                value={'User Attributes':persona.attr_persona,
                       'User preferences':persona.preference_persona}
                (Path(storage)/'profile-ready.json').write_text(json.dumps({
                    'ready':True,'attribute_groups':len(persona.attr_persona),
                    'preference_groups':len(persona.preference_persona),
                    'coverage':'episodic memory only; working-memory refresh unchanged',
                    'timestamp':time.time()},indent=2),encoding='utf8')
                return json.dumps(value,ensure_ascii=False)
            native.retrieve=profile_only
        update = native.update
        if args.optimization == 'prefetch':
            def optimized(records):
                native.update = update
                try:
                    cache=out/'preparation-cache'/method/Path(storage).parent.name
                    stats = prepare(native, method, records, model, cfg['max_api_concurrency'],cache)
                    (Path(storage)/'preparation-optimization.json').write_text(json.dumps(stats),encoding='utf8')
                finally:
                    native.update = optimized
            native.update = optimized
        return native
    # Stores are private; constructors are serialized; all API calls share one gate.
    saved={}
    if (out/'predictions.jsonl').exists():
        for line in (out/'predictions.jsonl').read_text(encoding='utf8').splitlines():
            row=json.loads(line);saved[row['id']]=row
    if args.method != 'gpg':
        from run_memory_pairing import encoder
        encoder('mem0' if args.method=='mem0' else 'pgmem')
    def execute(c):
            start=time.monotonic()
            started_unix=time.time()
            c=dict(c,_measurement_started=start)
            row = predict('fingertip',args.method,c,out,request=request,make_backend=backend,
                answer_limit=None,answer_effort='none',concise_reasoning=True,
                resume_item=saved.get(c['id']) if args.network_policy=='resilient' else None)
            row['attempt']=saved.get(c['id'],{}).get('attempt',0)+1
            row['track_wall_seconds']=time.monotonic()-start
            row['attempt_started_unix']=started_unix
            row['attempt_finished_unix']=time.time()
            row['preparation_wall_seconds']=sum(v for k,v in row['stage_seconds'].items() if k!='answer')
            return row
    pending=[c for c in work[:args.limit] if saved.get(c['id'],{}).get('status')!='complete'
             and (args.network_policy=='legacy' or (
                 saved.get(c['id'],{}).get('recovery_state')!='not_retryable'
                 and (args.retry_incomplete or args.retry_until_complete
                      or (saved.get(c['id'],{}).get('attempt',0)<3
                          and saved.get(c['id'],{}).get('recovery_active_seconds',0)<1800))))]
    def results():
        if args.network_policy=='resilient':
            from network_recovery import deferred_rows
            yield from deferred_rows(pending,execute,saved,args.track_workers,
                max_attempts=None if args.retry_until_complete else 3,
                max_active_seconds=None if args.retry_until_complete else 1800)
        else:
            with ThreadPoolExecutor(args.track_workers) as pool:
                for future in as_completed([pool.submit(execute,c) for c in pending]):yield future.result()
    with (out/'predictions.jsonl').open('a',encoding='utf8') as f:
        for row in results():
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            print(row['id'],row['status'],flush=True)
    if args.network_policy=='resilient':
        (out/'recovery-summary.json').write_text(json.dumps({
            'complete':[k for k,v in saved.items() if v.get('status')=='complete'],
            'unresolved':[{ 'id':k,'status':v.get('status'),'state':v.get('recovery_state'),
                          'attempts':v.get('attempt'),'failure_stage':v.get('failure_stage')}
                         for k,v in saved.items() if v.get('status')!='complete']},indent=2),encoding='utf8')
    print('Predictions ready; use the B Qwen scoring protocol after validation',flush=True)


if __name__=='__main__':main()
