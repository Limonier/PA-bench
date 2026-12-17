"""Offline self-check: no network, no model, no real data.

Covers the parts that break silently: adapter mapping, build wiring, snapshot
round-trip, every retrieval variant, and the metric arithmetic.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build as builder
import retrieve as retrieve_mod
import score as score_mod
from bench import build_key
from bench import longmemeval as lme
from bench import locomo as loc
from llm import StubClient

FAILURES = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "ok" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


SYNTH_LME = {
    "question_id": "q-ku-1",
    "question_type": "knowledge-update",
    "question": "What is my current gym?",
    "answer": "Riverside Gym",
    "question_date": "2025/03/10 (Mon) 10:00",
    "haystack_dates": ["2025/01/02 (Thu) 09:00", "2025/02/03 (Mon) 09:00", "2025/02/20 (Thu) 09:00"],
    "haystack_session_ids": ["s-old", "s-new", "s-filler"],
    "answer_session_ids": ["s-new"],
    "haystack_sessions": [
        [{"role": "user", "content": "I joined Hilltop Gym for the climbing wall."},
         {"role": "assistant", "content": "Hilltop is a solid choice."},
         {"role": "user", "content": "The climbing wall is great."},
         {"role": "assistant", "content": "Glad you like it."}],
        [{"role": "user", "content": "I switched gyms, now I go to Riverside Gym.",
          "has_answer": True},
         {"role": "assistant", "content": "Noted, Riverside Gym."},
         {"role": "user", "content": "Riverside has a pool."},
         {"role": "assistant", "content": "Nice."}],
        [{"role": "user", "content": "I like pasta with pesto."},
         {"role": "assistant", "content": "Pesto pasta is quick."}],
    ],
}

SYNTH_LOCOMO = [{
    "sample_id": "conv-1",
    "conversation": {
        "speaker_a": "Ana",
        "speaker_b": "Ben",
        "session_1": [
            {"speaker": "Ana", "dia_id": "D1:1", "text": "I adopted a greyhound named Pico."},
            {"speaker": "Ben", "dia_id": "D1:2", "text": "Lovely, how old?"},
            {"speaker": "Ana", "dia_id": "D1:3", "text": "Three years old."},
            {"speaker": "Ben", "dia_id": "D1:4", "text": "Great age."},
        ],
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_2": [
            {"speaker": "Ben", "dia_id": "D2:1", "text": "How is the dog?"},
            {"speaker": "Ana", "dia_id": "D2:2", "text": "Pico started agility classes."},
            {"speaker": "Ben", "dia_id": "D2:3", "text": "Fun."},
        ],
        "session_2_date_time": "3:10 pm on 20 June, 2023",
    },
    "qa": [{
        "question": "What is Ana's dog called?",
        "answer": "Pico",
        "evidence": ["D1:1", "D2:2"],
        "category": 1,
    }, {
        "question": "What classes did the dog start?",
        "answer": "agility classes",
        "evidence": ["D2:2"],
        "category": 1,
    }],
}]


def main() -> int:
    # -- adapters ----------------------------------------------------------
    instance = lme.to_instance(SYNTH_LME, max_sessions=None)
    check("lme qtype", instance.qtype == "knowledge-update", instance.qtype)
    check("lme gold session mapped", instance.gold_sessions == {1}, str(instance.gold_sessions))
    check("lme gold pair found", bool(instance.gold_pairs), str(sorted(instance.gold_pairs)))
    check("lme pairs count", instance.n_pairs() == 5, str(instance.n_pairs()))

    capped = lme.to_instance(SYNTH_LME, max_sessions=2)
    check("lme session cap keeps evidence", 1 in capped.gold_sessions, str(capped.summary()))
    check("lme cap applied", len(capped.sessions) == 2, str(len(capped.sessions)))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "locomo10.json"
        path.write_text(json.dumps(SYNTH_LOCOMO), encoding="utf-8")
        loc_instances = loc.load_instances(path)
        loco = next(iter(loc_instances.values()))
        check("locomo instances", len(loc_instances) == 2, str(len(loc_instances)))
        check("locomo gold sessions", loco.gold_sessions == {0, 1}, str(loco.gold_sessions))
        check("locomo gold pairs", len(loco.gold_pairs) == 2, str(sorted(loco.gold_pairs)))
        check("locomo speaker mapping", loco.sessions[0][0].role == "user")
        check("locomo questions share one graph",
              len({build_key(i) for i in loc_instances.values()}) == 1,
              str({build_key(i) for i in loc_instances.values()}))

        # -- build with a stub client -------------------------------------
        out = Path(tmp) / "graph"
        embed, nlp = builder.resources("stub")
        record = builder.build_instance(instance, StubClient(), out, embed, nlp,
                                        save_snapshot=True)
        check("build produced nodes", record["node_counts"]["c"] >= 5, str(record["node_counts"]))
        check("snapshot written", (out / "graph" / "graph" / "graph.json").exists())

        # -- snapshot round trip and retrieval variants --------------------
        module = builder.module_from_snapshot(out / "graph", embed, nlp)
        check("snapshot restored nodes",
              module.get_node_counts()["c"] == record["node_counts"]["c"],
              str(module.get_node_counts()))

        variants = [v for v in json.loads((ROOT / "config.json").read_text())["retrieval_ablation"]["variants"]]
        rows = retrieve_mod.evaluate_instance(module, instance, variants)
        check("every variant ran", len(rows) == len(variants), f"{len(rows)}/{len(variants)}")
        check("structural variants present",
              {"no_persona_level", "no_event_level"} <= {r["variant"] for r in rows})
        check("variant names preserved", {r["variant"] for r in rows} == set(variants))
        for row in rows:
            check(f"metric range {row['variant']}",
                  0.0 <= (row["session_recall"] or 0.0) <= 1.0, str(row["session_recall"]))

        by_variant = {r["variant"]: r for r in rows}
        check("no_expansion shrinks the pool",
              by_variant["no_expansion"]["pool_size"] <= by_variant["full"]["pool_size"],
              f"{by_variant['no_expansion']['pool_size']} vs {by_variant['full']['pool_size']}")
        check("budget_0.5x shrinks the final set",
              by_variant["budget_0.5x"]["n_final"] <= by_variant["full"]["n_final"],
              f"{by_variant['budget_0.5x']['n_final']} vs {by_variant['full']['n_final']}")
        check("graph untouched after ablation",
              module.get_node_counts()["c"] == record["node_counts"]["c"])

        # -- structural ablations prune node types, then restore exactly -------
        with retrieve_mod.node_prune(module._graph, {"s", "t"}):
            types = {n.node_type for n in module._graph.all_nodes()}
            check("persona prune leaves only c/e", types <= {"c", "e"}, str(types))
            check("persona prune drops no c/e",
                  module._graph.node_count_by_type()["c"] == record["node_counts"]["c"])
        check("persona prune restored",
              module.get_node_counts() == {k: module.get_node_counts()[k] for k in ("c", "e", "s", "t")}
              and module.get_node_counts()["c"] == record["node_counts"]["c"])

        with retrieve_mod.node_prune(module._graph, {"c", "e"}):
            types = {n.node_type for n in module._graph.all_nodes()}
            check("event prune leaves only s/t", types <= {"s", "t"}, str(types))
        check("event prune restored",
              module.get_node_counts()["c"] == record["node_counts"]["c"],
              str(module.get_node_counts()))

        rows_after = retrieve_mod.evaluate_instance(module, instance, ["full"])
        check("reuse after two prunes still works",
              rows_after[0]["n_final"] == by_variant["full"]["n_final"],
              f"{rows_after[0]['n_final']} vs {by_variant['full']['n_final']}")

        # -- aggregation ---------------------------------------------------
        agg = score_mod.aggregate(rows, group_keys=("variant",),
                                  metrics=("session_recall", "graph_contrib"))
        check("aggregate rows", len(agg) == len(variants), str(len(agg)))
        check("bootstrap ci produced", score_mod.bootstrap_ci([0.0, 1.0]) is not None)

    # -- scoring -----------------------------------------------------------
    check("f1 identical", score_mod.token_f1("Riverside Gym", "Riverside Gym") == 1.0)
    check("f1 partial", 0.0 < score_mod.token_f1("Riverside pool gym", "Riverside Gym") < 1.0)
    check("contains", score_mod.contains_gold("It is Riverside Gym now.", "Riverside Gym") == 1.0)
    check("normalize articles", score_mod.normalize("The Dog!") == "dog")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("all offline checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
