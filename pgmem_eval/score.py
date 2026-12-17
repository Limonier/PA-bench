"""Answer scoring and aggregation.

Retrieval metrics are the primary signal (they need no judge). These functions
score the optional end-to-end answers, and aggregate either kind into per-qtype
tables with bootstrap confidence intervals - the paper reports point estimates,
which is exactly what we do not want to do.
"""

from __future__ import annotations

import json
import random
import re
import string
from pathlib import Path
from typing import Dict, Iterable, List

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> str:
    lowered = str(text or "").lower().translate(_PUNCT)
    lowered = _ARTICLES.sub(" ", lowered)
    return " ".join(lowered.split())


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize(prediction).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = {}
    for token in pred_tokens:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in gold_tokens:
        if common.get(token, 0) > 0:
            common[token] -= 1
            overlap += 1
    if not overlap:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def contains_gold(prediction: str, gold: str) -> float:
    gold_norm = normalize(gold)
    if not gold_norm:
        return 0.0
    return float(gold_norm in normalize(prediction))


def score_answer(prediction: str, gold: str) -> Dict[str, float]:
    return {
        "f1": round(token_f1(prediction, gold), 4),
        "contains": contains_gold(prediction, gold),
        "exact": float(bool(normalize(gold)) and normalize(prediction) == normalize(gold)),
    }


def bootstrap_ci(values: Iterable[float], rounds: int = 2000, seed: int = 7,
                 alpha: float = 0.05):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    low = means[int(alpha / 2 * len(means))]
    high = means[int((1 - alpha / 2) * len(means)) - 1]
    return (round(low, 4), round(high, 4))


def aggregate(rows: List[Dict], group_keys=("variant", "bench", "qtype"),
              metrics=("session_recall", "pair_recall", "graph_contrib",
                       "aps_contrib", "pre_evidence_ratio", "f1", "contains")) -> List[Dict]:
    groups: Dict[tuple, List[Dict]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        groups.setdefault(key, []).append(row)

    out = []
    for key, members in sorted(groups.items(), key=lambda item: str(item[0])):
        entry = {k: v for k, v in zip(group_keys, key)}
        entry["n"] = len(members)
        for metric in metrics:
            values = [m.get(metric) for m in members if m.get(metric) is not None]
            if not values:
                continue
            entry[f"{metric}_mean"] = round(sum(values) / len(values), 4)
            entry[f"{metric}_ci"] = bootstrap_ci(values)
        entry["mean_n_final"] = round(sum(m.get("n_final", 0) for m in members) / len(members), 2)
        out.append(entry)
    return out


def read_jsonl(pattern: str) -> List[Dict]:
    rows: List[Dict] = []
    import glob
    for name in sorted(glob.glob(pattern)):
        path = Path(name)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def markdown_table(rows: List[Dict], columns: List[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            ci = row.get(f"{column}_ci") if not column.endswith("_ci") else None
            text = "" if value in (None, "") else f"{value}"
            if ci:
                text = f"{value} [{ci[0]}, {ci[1]}]"
            cells.append(text)
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule] + body)
