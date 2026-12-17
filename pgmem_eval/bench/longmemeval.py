"""LongMemEval adapter (ICLR 2025) — primary bench.

Why this bench: it is the only public long-term memory benchmark that annotates
knowledge updates, and it ships both session-level (`answer_session_ids`) and
turn-level (`has_answer` on individual turns) evidence, so retrieval quality can
be scored without any LLM judge.

Session cap: native `longmemeval_s` packs ~40 sessions per question (~115k tokens).
120 questions at that size is out of reach on CPU, so we keep every evidence
session and backfill with the chronologically earliest filler up to
`max_sessions_per_question`. Distractors stay in the history; only their count shrinks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from . import Instance, Turn


def load(path: Path) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"LongMemEval file must contain a list of instances: {path}")
    return data


def classify(raw: Dict) -> str:
    qid = str(raw.get("question_id", ""))
    if qid.endswith("_abs"):
        return "abstention"
    return str(raw.get("question_type", "unknown"))


def to_instance(raw: Dict, max_sessions: int | None = None) -> Instance:
    session_ids = [str(s) for s in raw.get("haystack_session_ids") or []]
    dates = [str(d) for d in raw.get("haystack_dates") or []]
    raw_sessions = raw.get("haystack_sessions") or []
    gold_ids = {str(s) for s in raw.get("answer_session_ids") or []}

    keep = list(range(len(raw_sessions)))
    if max_sessions and len(keep) > max_sessions:
        evidence = [i for i in keep if i < len(session_ids) and session_ids[i] in gold_ids]
        filler = [i for i in keep if i not in set(evidence)]
        keep = sorted(set(evidence) | set(filler[: max(0, max_sessions - len(evidence))]))

    sessions: List[List[Turn]] = []
    kept_ids: List[str] = []
    kept_dates: List[str] = []
    for index in keep:
        turns = []
        for turn in raw_sessions[index]:
            if isinstance(turn, dict):
                role = str(turn.get("role", "user"))
                content = str(turn.get("content", ""))
                has_answer = bool(turn.get("has_answer"))
            else:                                    # tolerate [role, content] pairs
                role, content, has_answer = str(turn[0]), str(turn[1]), False
            turns.append(Turn(role="user" if role == "user" else "assistant",
                              content=content, has_answer=has_answer))
        sessions.append(turns)
        kept_ids.append(session_ids[index] if index < len(session_ids) else str(index))
        kept_dates.append(dates[index] if index < len(dates) else "")

    instance = Instance(
        bench="longmemeval",
        qid=str(raw.get("question_id")),
        question=str(raw.get("question", "")),
        gold=str(raw.get("answer", "")),
        qtype=classify(raw),
        sessions=sessions,
        session_ids=kept_ids,
        dates=kept_dates,
        gold_sessions={i for i, sid in enumerate(kept_ids) if sid in gold_ids},
        meta={
            "question_date": raw.get("question_date"),
            "native_n_sessions": len(raw_sessions),
            "dropped_sessions": len(raw_sessions) - len(keep),
            "answer_session_ids": sorted(gold_ids),
        },
    )
    instance.gold_pairs = {p.key for p in instance.pairs() if p.has_answer}
    return instance


def load_instances(path: Path, max_sessions: int | None = None) -> Dict[str, Instance]:
    return {
        str(raw.get("question_id")): to_instance(raw, max_sessions=max_sessions)
        for raw in load(path)
    }
