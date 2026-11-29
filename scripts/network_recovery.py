"""Bounded transport retries and a durable caller-owned deferred work queue."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import random
import time

POLICY = dict(connect_seconds=10, first_content_seconds=30,
              idle_content_seconds=30, total_seconds=300,
              quick_window_seconds=10, quick_retries=2)


def transient(row):
    status = row.get('http_status')
    if status is not None and status != 200:
        return status in (408, 429) or 500 <= status < 600
    if row.get('finish_reason') == 'length':
        return False
    return row.get('status') in {
        'gaierror', 'TimeoutError', 'deadline', 'ConnectionRefusedError',
        'ConnectionResetError', 'ConnectionAbortedError', 'BrokenPipeError',
        'RemoteDisconnected', 'IncompleteRead', 'SSLEOFError', 'JSONDecodeError',
    } or row.get('status') == 'incomplete'


def retryable_item(row):
    calls = row.get('calls', [])
    failed = next((c for c in reversed(calls) if c.get('status') not in ('complete', 'cached')), {})
    evidence = (failed.get('diagnostic') or row.get('diagnostic') or {}).get('evidence', {})
    return transient(dict(evidence, status=failed.get('status', row.get('status')),
                          incomplete_reason=failed.get('incomplete_reason'),
                          finish_reason=failed.get('finish_reason')))


def deferred_rows(cases, execute, saved, workers, *, max_attempts=3,
                  cooldowns=(30, 120), max_active_seconds=1800):
    """Yield every attempt for immediate persistence; never retry based on score.

    At most one deferred retry runs alongside fresh work. If the service fails
    repeatedly, pause new submissions and let one request probe recovery.
    """
    cases=list(cases)
    fresh = deque(c for c in cases if not saved.get(c['id'],{}).get('retry_not_before_unix'))
    delayed = []
    for case in cases:
        at=saved.get(case['id'],{}).get('retry_not_before_unix')
        if at:delayed.append((time.monotonic()+max(0,at-time.time()),case))
    failures = 0
    circuit_until = 0
    prefer_retry = False
    with ThreadPoolExecutor(workers) as pool:
        running = {}
        while fresh or delayed or running:
            now = time.monotonic()
            retry_running = any(value[1] for value in running.values())
            capacity = 1 if failures >= workers else workers
            while len(running) < capacity and now >= circuit_until:
                ready = next((i for i, (at, _) in enumerate(delayed) if at <= now), None)
                is_retry = ready is not None and (not fresh or (not retry_running and prefer_retry))
                if is_retry:
                    _, case = delayed.pop(ready)
                    retry_running = True
                    prefer_retry = False
                elif fresh:
                    case = fresh.popleft()
                else:
                    break
                running[pool.submit(execute, case)] = (case, is_retry)
                if failures >= workers:
                    break
            if not running:
                wake = max(circuit_until, min((at for at, _ in delayed), default=now))
                time.sleep(min(1, max(.01, wake - now)))
                continue
            done, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                case, was_retry = running.pop(future)
                row = future.result()
                previous = saved.get(case['id'], {})
                row['attempt'] = previous.get('attempt', 0) + 1
                row['recovery_active_seconds'] = previous.get('recovery_active_seconds', 0) + row.get('track_wall_seconds', row.get('seconds', 0))
                ok = row.get('status') == 'complete'
                if ok:
                    failures = 0
                    circuit_until = 0
                    prefer_retry = True
                elif retryable_item(row):
                    failures += 1
                    if failures >= workers:
                        circuit_until = time.monotonic() + cooldowns[0]
                    if (max_attempts is None or row['attempt'] < max_attempts) and (max_active_seconds is None or row['recovery_active_seconds'] < max_active_seconds):
                        delay = max(cooldowns[min(row['attempt'] - 1, len(cooldowns) - 1)]*random.uniform(1,1.1),
                                    max(((c.get('diagnostic') or {}).get('evidence', {}).get('retry_after_seconds', 0) or 0 for c in row.get('calls', [])), default=0))
                        row['recovery_state'] = 'deferred'
                        row['retry_not_before_unix'] = time.time() + delay
                        delayed.append((time.monotonic() + delay, case))
                    else:
                        row['recovery_state'] = 'exhausted'
                else:
                    row['recovery_state'] = 'complete' if ok else 'not_retryable'
                if ok:
                    row['recovery_state'] = 'complete'
                saved[case['id']] = row
                yield row
