"""Normalised view of a benchmark instance, shared by both adapters.

PGMem consumes an ordered stream of (user_utterance, gt_response) pairs tagged with
(conv_id, turn_id). Both benches are session-structured, so we map

    conv_id  = chronological session index inside the instance
    turn_id  = pair index inside that session
    session_id = 0            (one graph per instance)

A "pair key" (conv_id, turn_id) is therefore the finest retrieval unit, and every
scored node can be traced back to the session and pair that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


@dataclass
class Turn:
    role: str                 # 'user' | 'assistant'
    content: str
    has_answer: bool = False
    span_id: str = ""         # LoCoMo dia_id, LongMemEval session id


@dataclass
class Pair:
    conv_id: int
    turn_id: int
    user: str
    assistant: str
    has_answer: bool = False
    span_ids: Tuple[str, ...] = ()

    @property
    def key(self) -> Tuple[int, int]:
        return (self.conv_id, self.turn_id)


@dataclass
class Instance:
    bench: str
    qid: str
    question: str
    gold: str
    qtype: str
    sessions: List[List[Turn]] = field(default_factory=list)
    session_ids: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    gold_sessions: Set[int] = field(default_factory=set)     # session indexes
    gold_pairs: Set[Tuple[int, int]] = field(default_factory=set)
    meta: Dict = field(default_factory=dict)

    # -- derived -----------------------------------------------------------
    def pairs(self) -> List[Pair]:
        out: List[Pair] = []
        for conv_id, session in enumerate(self.sessions):
            buffer: List[Turn] = []
            for turn in session:
                if turn.role == "user":
                    if buffer:
                        out.append(_pair(conv_id, out, buffer, None))
                        buffer = []
                    buffer.append(turn)
                else:
                    if buffer:
                        out.append(_pair(conv_id, out, buffer, turn))
                        buffer = []
            if buffer:
                out.append(_pair(conv_id, out, buffer, None))
        return out

    def n_pairs(self) -> int:
        return len(self.pairs())

    def summary(self) -> Dict:
        return {
            "bench": self.bench,
            "qid": self.qid,
            "qtype": self.qtype,
            "n_sessions": len(self.sessions),
            "n_pairs": self.n_pairs(),
            "n_turns": sum(len(s) for s in self.sessions),
            "n_gold_sessions": len(self.gold_sessions),
            "n_gold_pairs": len(self.gold_pairs),
        }


def _pair(conv_id: int, existing: List[Pair], user_turns: List[Turn], assistant_turn) -> Pair:
    user_text = "\n".join(t.content for t in user_turns)
    assistant_text = assistant_turn.content if assistant_turn else ""
    turns = list(user_turns) + ([assistant_turn] if assistant_turn else [])
    return Pair(
        conv_id=conv_id,
        turn_id=len([p for p in existing if p.conv_id == conv_id]),
        user=user_text,
        assistant=assistant_text,
        has_answer=any(t.has_answer for t in turns),
        span_ids=tuple(t.span_id for t in turns if t.span_id),
    )


def build_key(instance) -> str:
    """Graph identity: LoCoMo's ~200 questions per conversation share ONE history.

    LongMemEval gives every question its own haystack, so the question id is the
    graph key there; LoCoMo must key on the conversation, or the same history is
    re-ingested once per question (a ~200x waste).
    """
    return str(instance.meta.get("sample_id") or instance.qid)


CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

ADVERSARIAL_MARKERS = (
    "not mentioned",
    "no information",
    "not stated",
    "did not mention",
    "unknown",
)
