"""pgmem_eval — single entry point.

  python run.py manifest                      freeze the 120 + LoCoMo sample
  python run.py build  --bench longmemeval --limit 3 --embed stub
  python run.py retrieve --bench longmemeval
  python run.py answer --bench locomo
  python run.py score

Every subcommand is resumable: builds are cached on disk, and the LLM cache means
an interrupted run does not re-spend tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build as builder          # noqa: E402
import manifest as manifest_mod  # noqa: E402
import retrieve as retrieve_mod  # noqa: E402
import score as score_mod        # noqa: E402
from bench import build_key as _build_key  # noqa: E402
import bench as bench_mod        # noqa: E402

CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RUNS = ROOT / "runs"


def _instances(args):
    doc = manifest_mod.load_manifest()
    qids = None
    if args.bench == "longmemeval" and args.limit:
        qids = [i["qid"] for i in doc["items"] if i["bench"] == "longmemeval"][: args.limit]
    if args.bench == "locomo" and args.limit:
        qids = [i["qid"] for i in doc["items"] if i["bench"] == "locomo"][: args.limit]
    return manifest_mod.instances(args.bench, doc=doc, qids=qids)


def _run_dir(args) -> Path:
    path = RUNS / args.run
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_manifest(_args) -> None:
    frozen = manifest_mod.build()
    print(json.dumps(frozen["counts"], ensure_ascii=False, indent=2))
    print(f"inputs: {json.dumps(frozen['inputs'], ensure_ascii=False, indent=2)}")


def cmd_build(args) -> None:
    instances = _instances(args)
    out = _run_dir(args) / "build" / args.bench
    cache = ROOT / "cache" / "builder_calls.jsonl"
    ledger = ROOT / "cache" / "builder_ledger.jsonl"

    from llm import CachingClient, ChatClient, StubClient

    if args.embed == "stub":
        base = StubClient("builder")
    else:
        base = ChatClient("builder", ledger=ledger)
    client = CachingClient(base, cache, role="builder")
    embed, nlp = builder.resources(args.embed)

    # One graph per distinct history: LoCoMo's ~200 questions share one conversation,
    # so keying builds on the question id would re-ingest the same history 200 times.
    groups = {}
    for qid, instance in instances.items():
        groups.setdefault(bench_mod.build_key(instance), instance)
    print(f"[build] {len(instances)} questions -> {len(groups)} graphs", flush=True)

    records, started = [], time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(builder.build_instance, instance, client, out / _safe(key),
                        embed, nlp, None, True, args.log_calls): key
            for key, instance in groups.items()
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                record = future.result()
            except Exception as exc:                      # keep going, record the failure
                record = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
            record["build_key"] = key
            records.append(record)
            print(f"[build] {key} {record['status']} "
                  f"calls={record.get('llm_calls')} s={record.get('seconds')}", flush=True)

    summary = {
        "bench": args.bench,
        "questions": len(instances),
        "graphs": len(groups),
        "pairs": sum(r.get("n_pairs", 0) for r in records),
        "cached": sum(1 for r in records if r["status"] == "cached"),
        "built": sum(1 for r in records if r["status"] == "built"),
        "failed": sum(1 for r in records if r["status"] == "failed"),
        "seconds": round(time.monotonic() - started, 1),
        "cache_hits": getattr(client, "hits", 0),
        "builder_usage": getattr(base, "usage", {}),
        "builder_calls": getattr(base, "calls", 0),
        "records": records,
    }
    (_run_dir(args) / f"build_{args.bench}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))


def cmd_retrieve(args) -> None:
    instances = _instances(args)
    graph_root = _run_dir(args) / "build" / args.bench
    out = _run_dir(args) / "retrieval" / args.bench
    out.mkdir(parents=True, exist_ok=True)
    embed, nlp = builder.resources(args.embed)
    variants = CONFIG["retrieval_ablation"]["variants"]
    if args.variants:
        variants = [v.strip() for v in args.variants.split(",")]

    rows, missing, loaded = [], [], {}
    for qid, instance in instances.items():
        key = bench_mod.build_key(instance)
        snapshot = graph_root / _safe(key) / "graph"
        if not (snapshot / "graph" / "graph.json").exists():
            missing.append(qid)
            continue
        if key not in loaded:                     # one module serves every QA of a history
            loaded[key] = builder.module_from_snapshot(snapshot, embed, nlp)
        rows.extend(retrieve_mod.evaluate_instance(loaded[key], instance, variants))
        print(f"[retrieve] {qid} x{len(variants)} variants", flush=True)

    path = out / "retrieval.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"bench": args.bench, "rows": len(rows), "missing_graphs": len(missing),
                      "output": str(path)}, ensure_ascii=False, indent=2))


def cmd_answer(args) -> None:
    instances = _instances(args)
    graph_root = _run_dir(args) / "build" / args.bench
    out = _run_dir(args) / "answers" / args.bench
    out.mkdir(parents=True, exist_ok=True)
    embed, nlp = builder.resources(args.embed)

    from llm import ChatClient

    client = ChatClient("answerer", ledger=ROOT / "cache" / "answerer_ledger.jsonl")
    rows, loaded = [], {}
    for qid, instance in instances.items():
        key = bench_mod.build_key(instance)
        snapshot = graph_root / _safe(key) / "graph"
        if not (snapshot / "graph" / "graph.json").exists():
            continue
        if key not in loaded:
            loaded[key] = builder.module_from_snapshot(snapshot, embed, nlp)
        module = loaded[key]
        prepared = module.prepare_qa(instance.question, options=[])
        memory = prepared.retrieval_result.serialized or "No memory available."
        prompt, system = answer_prompt(instance, memory)
        result = client.complete([{"role": "system", "content": system},
                                  {"role": "user", "content": prompt}])
        text = result["content"].strip()
        row = {"qid": qid, "bench": instance.bench, "qtype": instance.qtype,
               "question": instance.question, "gold": instance.gold, "prediction": text,
               "usage": result["usage"], "seconds": result["seconds"],
               **score_mod.score_answer(text, instance.gold)}
        rows.append(row)
        print(f"[answer] {qid} f1={row['f1']}", flush=True)

    path = out / "answers.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "usage": client.usage, "calls": client.calls},
                     ensure_ascii=False, indent=2))


def answer_prompt(instance, memory: str):
    system = (
        "You are a helpful assistant answering a question about a user, using only the "
        "retrieved memory below. If the memory does not contain the answer, say that you "
        "do not know. Answer in one short phrase or sentence; do not explain."
    )
    prompt = (
        f"[Retrieved Memory]\n{memory}\n\n"
        f"[Question]\n{instance.question}\n\n"
        f"[Question again]\n{instance.question}\n\nAnswer:"
    )
    return prompt, system


def cmd_score(args) -> None:
    base = _run_dir(args)
    retrieval_rows = score_mod.read_jsonl(str(base / "retrieval" / "*" / "retrieval.jsonl"))
    answer_rows = score_mod.read_jsonl(str(base / "answers" / "*" / "answers.jsonl"))

    report = {"run": args.run, "retrieval_rows": len(retrieval_rows), "answer_rows": len(answer_rows)}
    if retrieval_rows:
        report["retrieval_by_variant"] = score_mod.aggregate(
            retrieval_rows, group_keys=("bench", "variant"),
            metrics=("session_recall", "pair_recall", "graph_contrib", "aps_contrib",
                     "pre_evidence_ratio"))
        report["retrieval_by_qtype"] = score_mod.aggregate(
            retrieval_rows, group_keys=("bench", "variant", "qtype"),
            metrics=("session_recall", "pair_recall", "graph_contrib"))
    if answer_rows:
        report["answers_by_type"] = score_mod.aggregate(
            answer_rows, group_keys=("bench", "qtype"), metrics=("f1", "contains", "exact"))

    (base / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    table = score_mod.markdown_table(
        report.get("retrieval_by_variant", []),
        ["bench", "variant", "n", "session_recall_mean", "pair_recall_mean",
         "graph_contrib_mean", "mean_n_final"])
    (base / "report.md").write_text(
        f"# pgmem_eval run `{args.run}`\n\n"
        f"retrieval rows: {len(retrieval_rows)} · answer rows: {len(answer_rows)}\n\n"
        f"## Retrieval by variant\n\n{table}\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_by_type")
                      and k != "retrieval_by_qtype"}, ensure_ascii=False, indent=2)[:4000])


def _safe(qid: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in qid)[:120]


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", default="v1", help="run directory under runs/")
    common.add_argument("--bench", default="longmemeval", choices=("longmemeval", "locomo"))
    common.add_argument("--limit", type=int, default=0, help="first N frozen items")
    common.add_argument("--embed", default=os.environ.get("PGMEM_EVAL_EMBED", "stub"),
                        choices=("stub", "hf"))
    common.add_argument("--workers", type=int,
                        default=CONFIG["models"]["builder"].get("workers", 8))
    common.add_argument("--variants", default="", help="comma-separated retrieval variants")
    common.add_argument("--log-calls", action="store_true", help="persist every internal prompt")

    parser = argparse.ArgumentParser(description="PGMem component evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("manifest", "build", "retrieve", "answer", "score"):
        sub.add_parser(name, parents=[common])
    args = parser.parse_args()

    {"manifest": cmd_manifest, "build": cmd_build, "retrieve": cmd_retrieve,
     "answer": cmd_answer, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
