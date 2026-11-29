"""Read-only failure attribution; reports contain no prompts or model responses."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
import time


LABELS = {
    'no_content_timeout': '规定时间内未收到有效内容',
    'content_stalled': '已输出内容后停顿超时',
    'client_deadline': '客户端达到调用时限',
    'authentication': '接口认证或权限拒绝',
    'rate_limit': '接口限流',
    'upstream_http': '上游HTTP错误',
    'network_before_submission': '提交前连接或域名解析失败',
    'transport_interrupted': '连接中断',
    'stream_incomplete': '响应流未正常结束',
    'model_token_limit': '模型输出达到长度上限',
    'model_output_format': '模型输出格式或字段不符合要求',
    'memory_router_output': '记忆路由器处理模型输出失败',
    'method_or_input': '记忆方法或输入处理异常',
    'unknown': '尚不能归类的失败',
}


def read_rows(path):
    rows=[];invalid=0
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            if not line.strip():continue
            try:rows.append(json.loads(line))
            except ValueError:invalid+=1
    return rows,invalid


def classify(row, call):
    diagnostic=call.get('diagnostic') or row.get('diagnostic') or {}
    evidence=diagnostic.get('evidence') or {}
    status=call.get('status',row.get('status'))
    http=evidence.get('http_status',call.get('http_status'))
    category=diagnostic.get('category')
    # Use errors only for classification; never copy arbitrary error text to reports.
    error=str(call.get('error',''))+' '+str(row.get('error',''))
    if http in (401,403):return 'authentication'
    if http==429:return 'rate_limit'
    if http and http!=200:return 'upstream_http'
    if category=='model_token_limit' or call.get('finish_reason')=='length':return 'model_token_limit'
    if evidence.get('timeout_kind')=='first_content':return 'no_content_timeout'
    if evidence.get('timeout_kind')=='content_idle':return 'content_stalled'
    if category=='network_before_submission':return category
    if category=='transport_interrupted':return category
    if call.get('incomplete_reason')=='missing_done' or category=='stream_ended_without_done':return 'stream_incomplete'
    if category in ('upstream_no_output_timeout','submission_timeout_unknown'):return 'no_content_timeout'
    if category in ('generation_stream_stalled','reasoning_stream_stalled'):return 'content_stalled'
    if status=='deadline' or category=='client_deadline':return 'client_deadline'
    if 'router failed after' in error:return 'memory_router_output'
    if any(s in error for s in ('JSONDecodeError','expected facts','expected memory','Invalid tool call')):return 'model_output_format'
    if status in ('method_error','client_error') or category=='method_or_input_error':return 'method_or_input'
    return 'unknown'


def write_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)


def method_report(folder, expected):
    rows,invalid=read_rows(folder/'predictions.jsonl')
    latest={r['id']:r for r in rows};events=[];history=defaultdict(list)
    try:settings=json.loads((folder/'experiment.json').read_text(encoding='utf8'))
    except (OSError,ValueError):settings={}
    total_limit=(settings.get('network_recovery') or {}).get('total_seconds',300)
    for line_index,row in enumerate(rows,1):
        history[row['id']].append(row)
        failures=[]
        for i,call in enumerate(row.get('calls',[])):
            if call.get('status')=='cached':continue
            # Quick transport retries belong to one logical call; count each wire attempt once.
            for j,wire in enumerate(call.get('transport_attempts') or [call]):
                if wire.get('status') not in ('complete','cached'):
                    failures.append((i,j,dict(wire,stage=call.get('stage'))))
        if row.get('status')!='complete' and not failures:
            failures=[(None,None,dict(status=row.get('status'),stage=row.get('failure_stage'),diagnostic=row.get('diagnostic')))]
        for i,j,call in failures:
            evidence=((call.get('diagnostic') or row.get('diagnostic') or {}).get('evidence') or {})
            seconds=evidence.get('seconds',call.get('seconds'))
            code=classify(row,call)
            event=dict(event_id=f'{folder.name}:{line_index}:{i}:{j}',method=folder.name,id=row['id'],
                event_scope='method_stage' if i is None else 'wire_attempt',
                track_attempt=row.get('attempt'),stage=call.get('stage'),status=call.get('status'),
                category=code,description=LABELS[code],elapsed_seconds=seconds,
                track_elapsed_seconds=row.get('track_wall_seconds',row.get('seconds')),
                evidence={k:evidence[k] for k in ('http_status','timeout_kind','answer_chars','reasoning_chars',
                    'done_received','connect_seconds','headers_seconds','first_answer_seconds','first_reasoning_seconds',
                    'last_output_seconds','retry_after_seconds') if k in evidence},
                submission_state=(call.get('diagnostic') or row.get('diagnostic') or {}).get('submission_state'),
                underlying_cause_confirmed=False,
                elapsed_exceeds_request_limit=isinstance(seconds,(int,float)) and seconds>total_limit+30,
                attempt_started_unix=row.get('attempt_started_unix'),attempt_finished_unix=row.get('attempt_finished_unix'),
                source_line=line_index,latest_track_status=latest[row['id']]['status'],
                eventually_recovered=latest[row['id']]['status']=='complete')
            if event['elapsed_exceeds_request_limit']:
                event['timing_note']='Elapsed time exceeds configured request limit; may include process/host suspension. Not confirmed API execution time.'
            events.append(event)
    by_track=[]
    for key,row in latest.items():
        track_events=[e for e in events if e['id']==key]
        by_track.append(dict(id=key,status=row['status'],attempts_recorded=len(history[key]),
            highest_track_attempt=max(r.get('attempt',1) for r in history[key]),inherited=bool(row.get('inherited_from')),
            last_failure_stage=row.get('failure_stage'),recovery_state=row.get('recovery_state'),
            last_failure_category=track_events[-1]['category'] if track_events else None,
            failed_wire_attempts=sum(e['event_scope']=='wire_attempt' for e in track_events),
            method_failure_events=sum(e['event_scope']=='method_stage' for e in track_events),
            retry_not_before_unix=row.get('retry_not_before_unix')))
    durations=[e['elapsed_seconds'] for e in events if isinstance(e['elapsed_seconds'],(int,float)) and not e['elapsed_exceeds_request_limit']]
    report=dict(method=folder.name,expected=expected,tracks_seen=len(latest),
        complete=sum(r['status']=='complete' for r in latest.values()),inherited_complete=sum(r['status']=='complete' and bool(r.get('inherited_from')) for r in latest.values()),
        attempt_records=len(rows),invalid_or_partial_lines=invalid,failure_events=len(events),
        failure_categories=dict(Counter(e['category'] for e in events)),
        failure_stages=dict(Counter(e['stage'] for e in events)),
        long_elapsed_events=sum(e['elapsed_exceeds_request_limit'] for e in events),
        normal_failure_seconds_median=statistics.median(durations) if durations else None,
        unresolved=[r for r in by_track if r['status']!='complete'],tracks=by_track)
    write_json(folder/'failure-report.json',report)
    tmp=folder/'failure-events.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events),encoding='utf8')
    tmp.replace(folder/'failure-events.jsonl')
    return report


def build_report(base,expected=100):
    base=Path(base)
    methods={m:method_report(base/m,expected) for m in ('omem','mem0') if (base/m).exists()}
    environment=json.loads((base/'environment-events.json').read_text(encoding='utf8')) if (base/'environment-events.json').exists() else []
    transition=json.loads((base/'queue-transition.json').read_text(encoding='utf8')) if (base/'queue-transition.json').exists() else None
    report=dict(updated_unix=time.time(),expected_per_method=expected,methods=methods,
        environment_events=environment,queue_transition=transition,
        attribution_policy='Classify observed failure layer; do not infer provider root cause from HTTP200, timeout, or local socket close. Long elapsed times may include suspension. No prompts, responses, credentials or arbitrary error messages exported.')
    write_json(base/'failure-report.json',report)
    lines=['# 实验失败原因报告','',f'更新时间（北京时间）：{datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")}','',
        '本报告区分可观察的失败现象与尚未证实的底层原因。客户端主动关闭连接产生的错误不直接等同于网络波动。','',
        '| 方法 | 完整答案 | 已记录失败事件 | 异常长耗时事件 |','|---|---:|---:|---:|']
    for m,r in methods.items():lines.append(f'| {m} | {r["complete"]}/{expected} | {r["failure_events"]} | {r["long_elapsed_events"]} |')
    for m,r in methods.items():
        lines+=['',f'## {m}','']
        lines += [f'- {LABELS[k]}：{v}次' for k,v in r['failure_categories'].items()]
        lines+=['','未完成题目：','']
        lines += [f'- {t["id"]}：最高第{t["highest_track_attempt"]}轮；阶段{t["last_failure_stage"]}；{LABELS.get(t["last_failure_category"],"无失败事件")}；状态{t["recovery_state"]}。' for t in r['unresolved']] or ['- 无。']
    if environment:lines+=['','## 运行环境','',f'已保存{len(environment)}条系统电源事件。异常长耗时可能包含电脑休眠或进程暂停；不将其直接当作模型实际等待时间。']
    if transition:lines+=['','## 队列调整','',f'当前选择：{transition.get("active_method")}；原阶段：{transition.get("previous_method")}；原因：{transition.get("reason")}。']
    tmp=base/'failure-report.md.tmp';tmp.write_text('\n'.join(lines)+'\n',encoding='utf8');tmp.replace(base/'failure-report.md')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--expected',type=int,default=100)
    args=parser.parse_args()
    report=build_report(args.output,args.expected)
    print(json.dumps({m:{k:r[k] for k in ('complete','failure_events','long_elapsed_events')} for m,r in report['methods'].items()}))
