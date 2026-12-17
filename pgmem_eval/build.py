"""Build one PGMem graph per instance from the instance's own history.

Everything here is wiring: the algorithm is the vendored official module
(`vendor/pgmem`, commit 879a7a9). We touch it only through its public
`GraphMemModule` API, so an upstream diff stays readable.

Construction cost is the whole reason this package exists: it scales with the
number of (user, assistant) pairs, which is why the bench adapters cap session
depth. Retrieval ablations never rebuild - see retrieve.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from runtime_io import write_json

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor" / "pgmem"
sys.path.insert(0, str(VENDOR))

import config_official_ref as _official  # noqa: E402  (needs sys.path first)

CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

# Ablation knobs that the official config already exposes.
BUDGET_KEYS = ("K_CONTEXT", "K_EPISODE", "K_STATE", "K_TRAIT", "K_APS",
               "K_T_FINAL", "K_SF", "K_EPISODE_FINAL")


def make_config(**overrides) -> SimpleNamespace:
    values = {name: getattr(_official, name) for name in dir(_official) if name.isupper()}
    pgmem = CONFIG["pgmem"]
    values.update(
        TEMPERATURE=0,
        MAX_TOKENS=CONFIG["models"]["answerer"].get("max_tokens", 4096),
        EMBEDDING_MODEL=pgmem["embedding_model"],
        SPACY_MODEL=pgmem["spacy_model"],
        TIME_PER_CONV_ID_HOURS=pgmem["time_per_conv_id_hours"],
        TIME_PER_TURN_MINUTES=pgmem["time_per_turn_minutes"],
        CHUNK_FACTOR={"default": pgmem["chunk_factor"]},
        SAVE_MEMORY_SNAPSHOTS=True,
        ENABLE_LLM_CALL_LOGGING=False,
        LLM_CALL_LOG_FIRST_N_SESSIONS=0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class StubEmbedder:
    """Deterministic bag-of-words embedding: enough to exercise ranking offline."""

    def __init__(self, dim: int = 64):
        import numpy as np
        self.np = np
        self.dim = dim

    def encode(self, text, convert_to_numpy=True, normalize_embeddings=True):
        vector = self.np.zeros(self.dim, dtype="float32")
        for token in str(text).lower().split():
            vector[hash(token) % self.dim] += 1.0
        norm = float((vector ** 2).sum() ** 0.5) or 1.0
        return (vector / norm).astype("float32")


class StubNLP:
    class _Chunk:
        def __init__(self, text):
            self.text = text
            self.root = SimpleNamespace(lemma_=text.lower())

    def __call__(self, text):
        import re
        words = re.findall(r"[A-Za-z]{3,}", str(text))
        return SimpleNamespace(noun_chunks=[self._Chunk(w) for w in words[:12]])


def resources(mode: str = "stub"):
    """Return (embed_model, nlp). 'hf' loads the paper's encoder and spaCy model."""
    if mode == "stub":
        return StubEmbedder(), StubNLP()
    if mode != "hf":
        raise ValueError(f"unknown embed mode {mode!r}; use stub or hf")
    from sentence_transformers import SentenceTransformer
    import spacy
    local = ROOT.parent / "digital_twin_methods/models/all-MiniLM-L6-v2"
    embed = SentenceTransformer(str(local) if local.exists() else CONFIG["pgmem"]["embedding_model"])
    try:
        nlp = spacy.load(CONFIG["pgmem"]["spacy_model"])
    except OSError:
        spacy.cli.download(CONFIG["pgmem"]["spacy_model"])
        nlp = spacy.load(CONFIG["pgmem"]["spacy_model"])
    return embed, nlp


def new_module(client, cfg, embed, nlp, call_log_dir: Path | None = None):
    from graphmem_module import GraphMemModule

    return GraphMemModule(
        llm_client=client,
        model_path=getattr(client, "model", "stub"),
        config=cfg,
        llm_log_dir=str(call_log_dir) if call_log_dir else None,
        embed_model=embed,
        nlp=nlp,
    )


def module_from_snapshot(snapshot_dir: Path, embed, nlp, cfg=None):
    from llm import StubClient

    module = new_module(StubClient(), cfg or make_config(), embed, nlp)
    module.load_snapshot(str(snapshot_dir))
    return module


def build_instance(instance, client, out_dir: Path, embed, nlp,
                   cfg=None, save_snapshot: bool = True, log_calls: bool = False) -> dict:
    cfg = cfg or make_config()
    if hasattr(client, 'local'): client.local.failure = None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = out_dir / "graph"
    if hasattr(client, 'local'): client.local.progress_path = out_dir / 'progress.json'

    if save_snapshot and (snapshot_dir / "graph" / "graph.json").exists():
        return {"status": "cached", "snapshot": str(snapshot_dir),
                "n_pairs": instance.n_pairs(), "seconds": 0.0}

    calls_before = getattr(client, "calls", 0)
    started = time.monotonic()
    module = new_module(client, cfg, embed, nlp,
                        call_log_dir=(out_dir / "llm_calls") if log_calls else None)

    for index, pair in enumerate(instance.pairs()):
        write_json(out_dir / 'progress.json', dict(pair=index,total=instance.n_pairs(),updated=time.time(),status='building'))
        module.process_turn(
            user_utterance=pair.user,
            gt_response=pair.assistant,
            conv_id=pair.conv_id,
            turn_id=pair.turn_id,
            session_id=0,
        )
        if getattr(getattr(client, "local", None), "failure", None):
            raise client.local.failure
    module.finalize_chunk(session_id=0)
    if getattr(getattr(client, "local", None), "failure", None):
        raise client.local.failure

    elapsed = time.monotonic() - started
    if save_snapshot:
        module.save_snapshot(str(snapshot_dir))
    write_json(out_dir / 'progress.json', dict(pair=instance.n_pairs(),total=instance.n_pairs(),updated=time.time(),status='built'))

    record = {
        "status": "built",
        "snapshot": str(snapshot_dir),
        "n_pairs": instance.n_pairs(),
        "seconds": round(elapsed, 2),
        "llm_calls": getattr(client, "calls", 0) - calls_before,
        "node_counts": module.get_node_counts(),
        "memory_stats": module.get_memory_stats(),
        "usage": getattr(client, "usage", {}),
    }
    (out_dir / "build.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
