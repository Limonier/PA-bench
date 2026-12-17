"""Freeze the evaluation set: which questions, at what session depth, with hashes.

Run once. The manifest refuses to overwrite itself, so a later run cannot silently
change the sample (the failure mode that makes reproduction claims untrustworthy).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA = ROOT / "data"
MANIFEST = ROOT / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_path(name: str) -> Path:
    for candidate in (DATA / name, DATA / "longmemeval" / name, DATA / "locomo" / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found under {DATA}; see README for download steps")


def sample_longmemeval(rng: random.Random) -> list:
    from bench import longmemeval as adapter

    path = _data_path(CONFIG["benches"]["longmemeval_files"][0])
    raw = adapter.load(path)
    strata = CONFIG["scale"]["longmemeval"]["strata"]
    buckets = {}
    for item in raw:
        buckets.setdefault(adapter.classify(item), []).append(item)

    selected = []
    for qtype, want in strata.items():
        pool = sorted(buckets.get(qtype, []), key=lambda r: str(r.get("question_id")))
        if len(pool) < want:
            raise ValueError(f"stratum {qtype}: need {want}, have {len(pool)}")
        selected.extend(rng.sample(pool, want))

    max_sessions = CONFIG["scale"]["longmemeval"]["max_sessions_per_question"]
    rows = []
    for item in selected:
        instance = adapter.to_instance(item, max_sessions=max_sessions)
        rows.append({
            "bench": "longmemeval",
            "qid": instance.qid,
            "qtype": instance.qtype,
            **{k: v for k, v in instance.summary().items() if k not in ("bench", "qid", "qtype")},
            "native_n_sessions": instance.meta["native_n_sessions"],
            "dropped_sessions": instance.meta["dropped_sessions"],
        })
    return rows, path


def sample_locomo() -> tuple:
    from bench import locomo as adapter

    path = _data_path(CONFIG["benches"]["locomo_files"][0])
    instances = adapter.load_instances(path)
    rows = [
        {
            "bench": "locomo",
            "qid": instance.qid,
            "qtype": instance.qtype,
            **{k: v for k, v in instance.summary().items() if k not in ("bench", "qid", "qtype")},
        }
        for instance in instances.values()
    ]
    return rows, path


def build() -> dict:
    if MANIFEST.exists():
        raise RuntimeError(f"{MANIFEST} already exists; frozen samples must not be resampled")
    rng = random.Random(CONFIG["pgmem"]["seed"])
    lme_rows, lme_path = sample_longmemeval(rng)
    loc_rows, loc_path = sample_locomo()

    zero_evidence = [r["qid"] for r in lme_rows if r["n_gold_sessions"] == 0 and r["qtype"] != "abstention"]
    if zero_evidence:
        raise ValueError(f"{len(zero_evidence)} LongMemEval questions lost their evidence "
                         f"sessions to the session cap: {zero_evidence[:3]}")

    manifest = {
        "revision": CONFIG["revision"],
        "seed": CONFIG["pgmem"]["seed"],
        "scale": CONFIG["scale"],
        "models": CONFIG["models"],
        "inputs": {
            str(lme_path.relative_to(ROOT)): sha256(lme_path),
            str(loc_path.relative_to(ROOT)): sha256(loc_path),
        },
        "counts": {
            "longmemeval": len(lme_rows),
            "locomo": len(loc_rows),
            "longmemeval_by_type": _tally(lme_rows),
            "locomo_by_type": _tally(loc_rows),
        },
        "items": lme_rows + loc_rows,
        "policy": {
            "graph": "one PGMem graph per instance, rebuilt from its own history only",
            "evidence": "gold answer, evidence spans and question never enter construction or retrieval",
            "retrieval_metrics": "session recall@B, pair recall@B, graph contribution, pre-evidence ratio",
            "ablation": "edge-type and expansion variants applied to one built graph at retrieval time",
        },
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _tally(rows) -> dict:
    out = {}
    for row in rows:
        out[row["qtype"]] = out.get(row["qtype"], 0) + 1
    return out


def load_manifest() -> dict:
    if not MANIFEST.exists():
        raise RuntimeError("manifest.json missing; run `python run.py manifest` first")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def instances(bench: str, doc: dict | None = None, qids=None) -> dict:
    """Materialise the frozen items of one bench as bench.Instance objects."""
    from bench import locomo as locomo_adapter
    from bench import longmemeval as lme_adapter

    doc = doc or load_manifest()
    frozen = {item["qid"]: item for item in doc["items"] if item["bench"] == bench}
    if qids:
        frozen = {qid: frozen[qid] for qid in qids}

    if bench == "longmemeval":
        path = _data_path(CONFIG["benches"]["longmemeval_files"][0])
        loaded = lme_adapter.load_instances(
            path, max_sessions=CONFIG["scale"]["longmemeval"]["max_sessions_per_question"])
    elif bench == "locomo":
        path = _data_path(CONFIG["benches"]["locomo_files"][0])
        loaded = locomo_adapter.load_instances(path)
    else:
        raise ValueError(f"unknown bench {bench!r}")

    missing = sorted(set(frozen) - set(loaded))
    if missing:
        raise RuntimeError(f"{len(missing)} frozen items not found in the source data: {missing[:3]}")
    return {qid: loaded[qid] for qid in frozen}


if __name__ == "__main__":
    frozen = build()
    print(json.dumps(frozen["counts"], ensure_ascii=False, indent=2))
