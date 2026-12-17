"""Retrieval-layer evaluation and PGMem component ablations.

The load-bearing idea of this package: build the graph ONCE, then evaluate many
variants against it. Edge-type and expansion ablations are applied to an already
built graph - they cost retrieval time, not token time. Only two variants need a
rebuild (dropping persona-level or event-level nodes changes extraction), and both
are cheaper than the full build because they skip LLM calls.

Metrics are computed against gold evidence, never against generated text, so no
judge is involved and the same numbers are reproducible on CPU:

  session_recall  fraction of gold sessions present in the final memory set
  pair_recall     fraction of gold (session, pair) spans present
  graph_contrib   fraction of gold sessions reached ONLY through evidence-edge
                  expansion (node score 0 = never a seed) - the graph's own share
  aps_contrib     fraction of gold sessions reached through the APS persona slot
  pre_evidence    share of the final set coming from sessions older than the
                  earliest gold session (stale pulling)
"""

from __future__ import annotations

import contextlib
import time
from typing import Dict, Iterable, List

import build as builder

BUDGET_KEYS = builder.BUDGET_KEYS
EVIDENCE_SUBTYPES = ("SUPPORT", "CONTRADICT", "SHIFT_TO")


def _import_vendor():
    from graph_store import (EVID_CONTRADICT, EVID_IRRELEVANT, EVID_SHIFT_TO,
                             EVID_SUPPORT, HeterogeneousGraph)
    from retriever import GraphRetriever
    return dict(EVID_SUPPORT=EVID_SUPPORT, EVID_CONTRADICT=EVID_CONTRADICT,
                EVID_SHIFT_TO=EVID_SHIFT_TO, EVID_IRRELEVANT=EVID_IRRELEVANT,
                HeterogeneousGraph=HeterogeneousGraph, GraphRetriever=GraphRetriever)


@contextlib.contextmanager
def edge_rewrite(graph, drop: Iterable[str]):
    """Temporarily turn selected evidence subtypes into IRRELEVANT.

    Applied at the data layer rather than inside the traversal so that the signed
    propagation, the shift-chain collapse and the serialisation all see the same
    ablated graph. IRRELEVANT is already excluded from expansion upstream.
    """
    v = _import_vendor()
    drop = {d.upper() for d in drop}
    target = v["EVID_IRRELEVANT"]
    saved_out = {nid: dict(map_) for nid, map_ in graph._evid_out.items()}
    saved_in = {nid: dict(map_) for nid, map_ in graph._evid_in.items()}
    try:
        for nid, map_ in graph._evid_out.items():
            for dst, subtype in map_.items():
                if subtype in drop:
                    graph._evid_out[nid][dst] = target
        for nid, map_ in graph._evid_in.items():
            for src, subtype in map_.items():
                if subtype in drop:
                    graph._evid_in[nid][src] = target
        yield
    finally:
        graph._evid_out = saved_out
        graph._evid_in = saved_in


@contextlib.contextmanager
def no_expansion():
    v = _import_vendor()
    original = v["GraphRetriever"]._expand_from

    def _skip(self, origin_id, pool):        # noqa: ANN001 - signature mirrors vendor
        return None

    v["GraphRetriever"]._expand_from = _skip
    try:
        yield
    finally:
        v["GraphRetriever"]._expand_from = original


@contextlib.contextmanager
def node_prune(graph, drop_types):
    """Temporarily remove whole node types (and every edge touching them).

    Used for the paper's two structural ablations:
      w/o persona-level  -> drop {'s','t'}  (State + Trait)
      w/o event-level    -> drop {'c','e'}  (Context + Episode)

    This prunes an existing graph instead of rebuilding it, which is exact for the
    retrieval stage but is NOT identical to a build-time ablation - see README 7.1:
    in the official code the Trait call is triggered by the Episode chain, so a
    build-time event-off would also starve Traits and mean something else.
    """
    drop_types = set(drop_types)
    saved = {name: getattr(graph, name) for name in
             ("_nodes", "_creation_order", "_src_out", "_src_in", "_evid_out", "_evid_in")}
    drop = {nid for nid, node in graph._nodes.items() if node.node_type in drop_types}
    try:
        graph._nodes = {k: v for k, v in saved["_nodes"].items() if k not in drop}
        graph._creation_order = [n for n in saved["_creation_order"] if n not in drop]
        graph._src_out = {k: {d for d in v if d not in drop}
                          for k, v in saved["_src_out"].items() if k not in drop}
        graph._src_in = {k: {s for s in v if s not in drop}
                         for k, v in saved["_src_in"].items() if k not in drop}
        graph._evid_out = {k: {d: st for d, st in v.items() if d not in drop}
                           for k, v in saved["_evid_out"].items() if k not in drop}
        graph._evid_in = {k: {s: st for s, st in v.items() if s not in drop}
                          for k, v in saved["_evid_in"].items() if k not in drop}
        yield
    finally:
        for name, value in saved.items():
            setattr(graph, name, value)


@contextlib.contextmanager
def config_patch(module, **overrides):
    cfg = module._cfg
    saved = {key: getattr(cfg, key) for key in overrides}
    for key, value in overrides.items():
        setattr(cfg, key, value)
    try:
        yield
    finally:
        for key, value in saved.items():
            setattr(cfg, key, value)


def scaled_budget(module, factor: float) -> Dict[str, int]:
    cfg = module._cfg
    return {key: max(1, int(round(getattr(cfg, key) * factor))) for key in BUDGET_KEYS}


def apply_variant(module, name: str):
    """Return a context manager implementing one ablation variant."""
    cfg = module._cfg
    graph = module._graph

    if name == "full":
        return contextlib.nullcontext()
    if name == "no_expansion":
        return no_expansion()
    if name == "no_support":
        return edge_rewrite(graph, ["SUPPORT"])
    if name == "no_contradict":
        return edge_rewrite(graph, ["CONTRADICT"])
    if name == "no_shift":
        return edge_rewrite(graph, ["SHIFT_TO"])
    if name == "no_persona_level":
        return node_prune(graph, {"s", "t"})
    if name == "no_event_level":
        return node_prune(graph, {"c", "e"})
    if name == "seed_only_no_aps":
        return config_patch(module, K_APS=0)
    if name == "hop_1":
        return config_patch(module, SIGN_PROP_HOP_CAP=1)
    if name.startswith("lambda_"):
        return config_patch(module, W_SR=float(name.split("_", 1)[1]))
    if name.startswith("budget_") and name.endswith("x"):
        return config_patch(module, **scaled_budget(module, float(name[7:-1])))
    raise ValueError(f"unknown retrieval variant {name!r}")


def measure(instance, retrieval) -> Dict:
    final = list(retrieval.all_final_nodes)
    gold_sessions = set(instance.gold_sessions)
    gold_pairs = set(instance.gold_pairs)

    sessions = {node.conv_id for node in final}
    pairs = {(node.conv_id, node.turn_id) for node in final}

    # node_scores contains scores for ALL graph nodes, not just chosen seeds.
    direct_ids = {n.node_id for group in (retrieval.seed_contexts, retrieval.seed_episodes,
                  retrieval.seed_states, retrieval.seed_traits, retrieval.active_persona) for n in group}
    expansion_only = [n for n in final if n.node_id not in direct_ids]
    expansion_sessions = {n.conv_id for n in expansion_only}
    aps_ids = {n.node_id for n in retrieval.active_persona}
    aps_sessions = {n.conv_id for n in final if n.node_id in aps_ids}

    row = {
        "qid": instance.qid,
        "bench": instance.bench,
        "qtype": instance.qtype,
        "n_final": len(final),
        "pool_size": len(retrieval.pool_nodes),
        "n_gold_sessions": len(gold_sessions),
        "n_gold_pairs": len(gold_pairs),
        "session_recall": _ratio(sessions & gold_sessions, gold_sessions),
        "pair_recall": _ratio(pairs & gold_pairs, gold_pairs),
        "graph_contrib": _ratio(expansion_sessions & gold_sessions, gold_sessions),
        "aps_contrib": _ratio(aps_sessions & gold_sessions, gold_sessions),
        "expansion_nodes": len(expansion_only),
        "top_score": max((retrieval.node_scores.get(n.node_id, 0.0) for n in final), default=0.0),
    }
    if gold_sessions:
        oldest = min(gold_sessions)
        stale = [n for n in final if n.conv_id < oldest]
        row["pre_evidence_ratio"] = _ratio(len(stale), len(final))
    else:
        row["pre_evidence_ratio"] = None
    row["hit_any"] = bool(sessions & gold_sessions)
    return row


def _ratio(numerator, denominator) -> float | None:
    num = numerator if isinstance(numerator, int) else len(numerator)
    den = denominator if isinstance(denominator, int) else len(denominator)
    if not den:
        return None
    return round(num / den, 4)


def evaluate_instance(module, instance, variants: List[str]) -> List[Dict]:
    rows = []
    for name in variants:
        with apply_variant(module, name):
            started = time.monotonic()
            prepared = module.prepare_qa(instance.question, options=[])
            seconds = time.monotonic() - started
            row = measure(instance, prepared.retrieval_result)
            row["variant"] = name
            row["retrieve_seconds"] = round(seconds, 3)
            rows.append(row)
    return rows
