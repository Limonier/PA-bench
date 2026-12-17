"""LoCoMo adapter (ACL 2024) — secondary bench.

Why this bench: every QA carries `evidence` as a list of dialogue ids (`D3:7`),
so turn-level retrieval accuracy is computable with no judge, and the question set
contains multi-hop and adversarial categories that stress cross-session expansion
and abstention respectively.

Speaker mapping: LoCoMo is a two-party chat; `speaker_a` becomes the user role and
`speaker_b` the assistant role, because PGMem reasons over (user utterance, reply)
pairs. The mapping is recorded in `meta` and is the only lossy step.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from . import ADVERSARIAL_MARKERS, CATEGORY_NAMES, Instance, Turn

_SESSION_KEY = re.compile(r"^session_(\d+)$")


def load(path: Path) -> List[Dict]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = [data]
    return data


def _sessions(conversation: Dict) -> List[int]:
    return sorted(
        int(match.group(1))
        for key in conversation
        if (match := _SESSION_KEY.match(str(key)))
    )


def _category(raw) -> str:
    if isinstance(raw, int):
        return CATEGORY_NAMES.get(raw, f"category-{raw}")
    text = str(raw or "").strip().lower()
    return text or "unknown"


def to_instance(sample: Dict) -> Instance:
    conversation = sample.get("conversation") or {}
    qa = sample.get("qa") or []
    if len(qa) != 1:
        raise ValueError("to_instance expects exactly one QA; use load_instances")
    return _build(sample, qa[0], 0)


def _build(sample: Dict, qa: Dict, index: int) -> Instance:
    conversation = sample.get("conversation") or {}
    speaker_a = str(conversation.get("speaker_a", "speaker_a"))
    evidence = {str(e) for e in (qa.get("evidence") or [])}

    sessions: List[List[Turn]] = []
    session_ids: List[str] = []
    dates: List[str] = []
    gold_sessions = set()

    for position, number in enumerate(_sessions(conversation)):
        turns: List[Turn] = []
        hit = False
        for turn in conversation.get(f"session_{number}") or []:
            dia_id = str(turn.get("dia_id", ""))
            speaker = str(turn.get("speaker", ""))
            contained = dia_id in evidence
            hit = hit or contained
            turns.append(Turn(
                role="user" if speaker == speaker_a else "assistant",
                content=str(turn.get("text", "")),
                has_answer=contained,
                span_id=dia_id,
            ))
        sessions.append(turns)
        session_ids.append(f"session_{number}")
        dates.append(str(conversation.get(f"session_{number}_date_time", "")))
        if hit:
            gold_sessions.add(position)

    category = _category(qa.get("category"))
    answer_text = str(qa.get("answer", ""))
    if category == "adversarial" and not evidence:
        category = "adversarial"

    instance = Instance(
        bench="locomo",
        qid=f"{sample.get('sample_id')}#{index}",
        question=str(qa.get("question", "")),
        gold=answer_text,
        qtype=category,
        sessions=sessions,
        session_ids=session_ids,
        dates=dates,
        gold_sessions=gold_sessions,
        meta={
            "sample_id": sample.get("sample_id"),
            "speaker_a": speaker_a,
            "speaker_b": conversation.get("speaker_b"),
            "evidence": sorted(evidence),
            "is_adversarial": category == "adversarial" or _looks_adversarial(answer_text),
        },
    )
    instance.gold_pairs = {p.key for p in instance.pairs() if p.has_answer}
    return instance


def _looks_adversarial(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in ADVERSARIAL_MARKERS)


def load_instances(path: Path) -> Dict[str, Instance]:
    """Every QA of every conversation, keyed by `<sample_id>#<qa index>`."""
    out: Dict[str, Instance] = {}
    for sample in load(path):
        for index, qa in enumerate(sample.get("qa") or []):
            instance = _build(sample, qa, index)
            out[instance.qid] = instance
    return out
