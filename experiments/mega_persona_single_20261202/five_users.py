"""Four chronological disclosure batches per user, followed by fixed-policy target scoring."""
import concurrent.futures
import getpass
import os
import time
import sys
import json
import threading
from pathlib import Path
import numpy as np
from run import read, save
from main import events, profile, reader
from main.attention import Policy
from main.client import Client

ROOT = Path(__file__).resolve().parent
USERS = ("1448", "22", "1108", "3", "320")
OUT = ROOT / "runs" / "five-users-four-batches"

def question(r):
    return {"text": r["text"], "options": r["options"]}

def record(r):
    import json
    return {"id": r["id"], "text": json.dumps(
        {k: r[k] for k in ("text", "options", "answer")}, ensure_ascii=False)}

def run_user(user, dataset, answer_pool):
    folder = OUT / user
    folder.mkdir(parents=True, exist_ok=True)
    client = Client()
    save_lock = threading.Lock()
    if (folder / "calls.json").exists():
        client.calls = read(folder / "calls.json")
    def call(role, data, **kwargs):
        attempts = 1 if role == "answer" else 8
        initial_format = kwargs.pop("format_variant", 0)
        for attempt in range(attempts):
            try:
                return client(role, data, format_variant=(initial_format+attempt)%(6 if role == "answer" else 4), **kwargs)
            except (OSError, RuntimeError, ValueError) as exc:
                if role != "answer" and not isinstance(exc, OSError):
                    raise
                if attempt == attempts - 1:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
            finally:
                with save_lock:
                    save(folder / "calls.json", list(client.calls))
    policy = Policy()
    rng = np.random.default_rng(42)
    state = dict(history=[], events=[], profile=dict(traits=[], audit=[]))
    history = dataset["histories"][user]
    assert all(r["answer"] in r["options"] for r in history)
    stats = []
    for n, indices in enumerate(np.array_split(np.arange(len(history)), 4), 1):
        rows = [history[int(i)] for i in indices]
        simulated = rows if n < 4 else []
        gradients = {}
        prediction_path = folder / f"predictions-{n:02}.json"
        cached = read(prediction_path) if simulated and prediction_path.exists() else []
        by_id = {p["id"]: p for p in cached}
        pending = []
        first_path = folder / f"partial-{n:02}.json"
        first = read(first_path) if first_path.exists() else {}
        for r in simulated:
            q = question(r)
            gold = r["options"].index(r["answer"])
            evidence, trace, cost, grad = policy.select(q, state, rng, True, 256)
            if r["id"] in by_id:
                item = by_id[r["id"]]
                assert item["id"] == r["id"] and item["gold"] == gold
                assert item["reference_tokens"] == cost
                gradients[r["id"]] = item["reward"] * grad
                continue
            pending.append((r["id"], q, gold, evidence, trace, cost, grad))
        def predict(item, attempt):
            rid, q, gold, evidence, trace, cost, grad = item
            # Prior exact-format H143 calls timed out repeatedly. Preserve all JSON values.
            variant = (attempt + (4 if rid == "H143" else 0)) % 6
            def answer_call(role, data):
                return call(role, data, format_variant=variant,
                            timeout=900 if rid == "H143" or attempt >= 2 else 300,
                            context=dict(batch=n, question_id=rid, phase="simulation", arm="evidence" if data["evidence"] else "profile_only", attempt=attempt))
            with save_lock:
                pred = first.get(rid)
            if pred is None:
                pred = reader.answer(answer_call, q, state["profile"]["traits"], evidence)
                with save_lock:
                    first[rid] = pred
                    save(first_path, first)
            empty = reader.answer(answer_call, q, state["profile"]["traits"], []) if evidence else pred
            return pred, empty
        for attempt in range(8):
            retry = []
            futures = {answer_pool.submit(predict, item, attempt): item for item in pending}
            for future in concurrent.futures.as_completed(futures):
                item = futures[future]
                rid, q, gold, evidence, trace, cost, grad = item
                try:
                    pred, empty = future.result()
                except (OSError, RuntimeError, ValueError) as exc:
                    retry.append(item)
                    print(user, "deferred", n, rid, type(exc).__name__, flush=True)
                    continue
                score = reader.score(q, pred, gold)
                baseline = reader.score(q, empty, gold)
                reward = score - baseline - .02 * cost / 256
                by_id[rid] = dict(id=rid, prediction=pred, gold=gold, score=score,
                                  empty_prediction=empty, empty_score=baseline,
                                  reward=reward, trace=trace, reference_tokens=cost)
                gradients[rid] = reward * grad
                save(prediction_path, [by_id[r["id"]] for r in simulated if r["id"] in by_id])
            pending = retry
            if not pending:
                break
        if pending:
            raise RuntimeError(f"batch {n}: {len(pending)} unanswered after retries")
        predictions = [by_id[r["id"]] for r in simulated]
        if simulated:
            policy.w += .03 * np.mean([gradients[r["id"]] for r in simulated], axis=0)
        checkpoint = folder / f"batch-{n:02}.json"
        if checkpoint.exists():
            done = read(checkpoint)
            state = done["state"]
            stats.append(done["stats"])
            assert np.allclose(policy.w, done["stats"]["weights"])
            policy.w = np.array(done["stats"]["weights"], dtype=float)
            continue
        records = [record(r) for r in rows]
        event_path = folder / f"event-raw-{n:02}.json"
        recovered_files = {"1448": "events-3138c8aa82bf4be88354cc7d97a4dc1c.txt",
                           "3": "events-7e4dae7c08d94b21bbb237e6a7045852.txt"}
        if user in recovered_files and n == 1 and not event_path.exists():
            raw = (ROOT / "runs/raw-responses" / recovered_files[user]).read_text(encoding="utf8")
            recovered, end = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
            assert not raw[raw.index("{")+end:].strip().strip("`").strip()
            save(event_path, recovered)
        def event_call(role, data):
            if event_path.exists():
                result = read(event_path)
            else:
                result = call(role, data, context=dict(batch=n, phase="events"))
                save(event_path, result)
            expected_fields = {"event","time","situation","action","related","sources"}
            # Preserve raw response; ignore extra metadata only when all required fields exist.
            return {"events":[{k:r[k] for k in expected_fields} if expected_fields<=set(r) else r
                              for r in result["events"]]}
        try:
            ledger = events.update(event_call, state["events"], records)
        except (ValueError, KeyError, TypeError):
            if event_path.exists():
                event_path.rename(event_path.with_name(f"event-invalid-{n:02}-{time.time_ns()}.json"))
            raise
        history_visible = state["history"] + records
        payload = profile.profile_input(ledger, history_visible, state["profile"])
        payload["batch_feedback"] = predictions
        portrait = profile.build(lambda role, data, **kw: call(role, data, context=dict(batch=n, phase="profile"), **kw), payload)
        state = dict(history=history_visible, events=ledger, profile=portrait)
        stat = dict(batch=n, count=len(predictions), history_count=len(rows),
                    simulated=bool(simulated),
                    accuracy=float(np.mean([p["score"] for p in predictions])) if predictions else None,
                    empty_accuracy=float(np.mean([p["empty_score"] for p in predictions])) if predictions else None,
                    mean_reward=float(np.mean([p["reward"] for p in predictions])) if predictions else None,
                    weights=policy.w.tolist())
        stats.append(stat)
        save(checkpoint, dict(state=state, stats=stat))
        print(user, stat, flush=True)
    targets = [t for t in dataset["targets"] if t["user"] == user]
    final_path = folder / "final-predictions.json"
    summary_path = folder / "summary.json"
    prior = read(final_path) if final_path.exists() else (
        read(summary_path)["targets"] if summary_path.exists() else [])
    final = {r["id"]:r for r in prior}
    pending = []
    for target in targets:
        if target["id"] in final:
            assert final[target["id"]]["gold"] == target["gold"]
            continue
        q = question(target["question"])
        evidence, trace, _, _ = policy.select(q, state, rng, False, 256)
        pending.append((target,q,evidence,trace))
    def final_answer(item, attempt):
        target,q,evidence,trace = item
        def answer_call(role,data):
            return call(role,data,format_variant=attempt%6, timeout=900 if attempt >= 2 else 300,
                        context=dict(question_id=target["id"], phase="final", attempt=attempt))
        pred = reader.answer(answer_call,q,state["profile"]["traits"],evidence)
        return dict(id=target["id"],prediction=pred,gold=target["gold"],
                    score=reader.score(q,pred,target["gold"]),trace=trace)
    for attempt in range(8):
        retry = []
        jobs = {answer_pool.submit(final_answer,item,attempt):item for item in pending}
        for job in concurrent.futures.as_completed(jobs):
            try:
                result = job.result()
            except (OSError,RuntimeError,ValueError) as exc:
                retry.append(jobs[job])
                print(user,"deferred final",jobs[job][0]["id"],type(exc).__name__,flush=True)
                continue
            final[result["id"]] = result
            save(final_path,[final[t["id"]] for t in targets if t["id"] in final])
        pending = retry
        if not pending:
            break
    if pending:
        raise RuntimeError(f"final: {len(pending)} unanswered after retries")
    final = [final[t["id"]] for t in targets]
    assert len(final) == len(targets)
    save(summary_path, dict(batches=stats, targets=final))
    return user

def main():
    data = read(ROOT.parents[1] / "mega_stratified150" / "dataset.json")
    expanded = OUT / "final-targets-100.json"
    if expanded.exists():
        data["targets"] = read(expanded)
    users = tuple(sys.argv[1:]) or USERS
    assert set(users) <= set(USERS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("SII_QWEN_KEY", "SII_NEX_KEY"):
        if not os.environ.get(name):
            os.environ[name] = getpass.getpass(name + ": ")
    def completed(user):
        path = OUT/user/"summary.json"
        expected = {t["id"] for t in data["targets"] if t["user"]==user}
        return path.exists() and {t["id"] for t in read(path)["targets"]}==expected
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as answer_pool, concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(run_user, user, data, answer_pool): user for user in users
                if not completed(user)}
        for job in concurrent.futures.as_completed(jobs):
            try:
                print("complete", job.result(), flush=True)
            except Exception as exc:
                print("failed", jobs[job], type(exc).__name__, str(exc), flush=True)
    if not all(completed(u) for u in users):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
