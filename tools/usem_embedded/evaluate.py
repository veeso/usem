"""Held-out scores, as esp-agent would route and search, and the quality limits."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from usem_embedded.embed import StaticTable, embed, encode_ids, load_model
from usem_embedded.groups import stable_hash
from usem_embedded.pins import (
    MIN_KNOWN_TOKEN_RATIO,
    MIN_MARGIN,
    MIN_SIMILARITY,
    SAMPLE_SEED,
)
from usem_embedded.split import ROUTING_EXAMPLES, read_records

RELATIVE_FLOOR = 0.95
MAX_LOSS_POINTS = 0.02


@dataclass(frozen=True)
class RoutingScore:
    """`outcomes` is true when the case went right: routed, or a negative ignored."""

    accuracy: float
    wrong_actions: int
    outcomes: dict[str, bool]


@dataclass(frozen=True)
class RetrievalScore:
    hit_rate: float
    outcomes: dict[str, bool]


def routing_examples(commands: Sequence[dict]) -> dict[str, list[str]]:
    """The training examples of every intent, picked by group hash."""
    intents: dict[str, list[dict]] = {}
    for command in commands:
        if command["split"] == "train" and not command["negative"]:
            intents.setdefault(command["intent"], []).append(command)
    return {
        intent: [
            record["text"]
            for record in sorted(
                records, key=lambda r: (stable_hash(r["group"]), r["id"])
            )[:ROUTING_EXAMPLES]
        ]
        for intent, records in sorted(intents.items())
    }


def _decide(
    model: StaticTable,
    text: str,
    labels: list[str],
    vectors: np.ndarray,
    owners: np.ndarray,
) -> str | None:
    """`SemanticClassifier::decide` with `MatchPolicy::DEFAULT`: a label or nothing."""
    ids = encode_ids(model, text, keep_unk=True)
    known = sum(i != model.unk_id for i in ids)
    if not known or np.float32(known) / np.float32(len(ids)) < np.float32(
        MIN_KNOWN_TOKEN_RATIO
    ):
        return None
    query = embed(model, [text])[0]
    if not query.any():
        return None
    similarities = vectors @ query
    scores = np.full(len(labels), -np.inf, dtype=np.float32)
    np.maximum.at(scores, owners, similarities)
    best_index = int(np.argmax(scores))
    best = scores[best_index]
    minimum, margin = np.float32(MIN_SIMILARITY), np.float32(MIN_MARGIN)
    if best < minimum:
        return None
    contenders = (scores >= minimum) & ((scores == best) | (best - scores < margin))
    return labels[best_index] if contenders.sum() == 1 else None


def routing(
    model: StaticTable, commands: Sequence[dict], examples: Mapping[str, Sequence[str]]
) -> RoutingScore:
    labels = list(examples)
    texts = [text for label in labels for text in examples[label]]
    owners = np.array([i for i, label in enumerate(labels) for _ in examples[label]])
    vectors = embed(model, texts)
    outcomes: dict[str, bool] = {}
    positives = correct = wrong_actions = 0
    for command in commands:
        label = _decide(model, command["text"], labels, vectors, owners)
        if command["negative"]:
            wrong_actions += label is not None
            outcomes[command["id"]] = label is None
        else:
            positives += 1
            correct += label == command["intent"]
            outcomes[command["id"]] = label == command["intent"]
    return RoutingScore(correct / max(positives, 1), wrong_actions, outcomes)


def hit_at_k(
    model: StaticTable, queries: Sequence[dict], passages: Sequence[dict], k: int = 3
) -> RetrievalScore:
    """A query hits when one of its passages is among the `k` closest of the pool."""
    pool = embed(model, [passage["text"] for passage in passages])
    ids = [passage["id"] for passage in passages]
    vectors = embed(model, [query["text"] for query in queries])
    return hit_at_k_vectors(queries, vectors, ids, pool, k)


def hit_at_k_vectors(
    queries: Sequence[dict],
    vectors: np.ndarray,
    ids: Sequence[str],
    pool: np.ndarray,
    k: int = 3,
) -> RetrievalScore:
    """Score queries and passages whose embeddings are already available."""
    scores = vectors @ pool.T
    # A stable sort keeps insertion order on ties, as the esp-agent index does.
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    outcomes = {
        query["id"]: any(ids[i] in query["passage_ids"] for i in row)
        for query, row in zip(queries, top.tolist(), strict=True)
    }
    return RetrievalScore(sum(outcomes.values()) / max(len(outcomes), 1), outcomes)


def general_hit_at_k(
    model: StaticTable, general: Sequence[dict], paragraphs: Sequence[dict], k: int = 3
) -> RetrievalScore:
    """SQuAD retrieval: a regression measure, never a gate."""
    passages = [{"id": p["paragraph"], "text": p["paragraph"]} for p in paragraphs]
    queries = [
        {"id": q["id"], "text": q["question"], "passage_ids": [q["paragraph"]]}
        for q in general
    ]
    return hit_at_k(model, queries, passages, k)


def paired_bootstrap(
    a: ArrayLike, b: ArrayLike, resamples: int = 10_000, seed: int = SAMPLE_SEED
) -> tuple[float, float, float]:
    """Mean difference `a - b` of paired outcomes with its 95% interval."""
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    picks = np.random.default_rng(seed).integers(
        len(differences), size=(resamples, len(differences))
    )
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def shortfalls(
    candidate: Mapping, control: Mapping, max_loss: float = MAX_LOSS_POINTS
) -> list[str]:
    """The quality limits a candidate misses against the control on the same cases."""
    missed = [
        name
        for name in ("routing_accuracy", "hit_at_3")
        if candidate[name] <= RELATIVE_FLOOR * control[name]
        or control[name] - candidate[name] > max_loss + 1e-9
    ]
    if candidate["wrong_actions"] > control["wrong_actions"]:
        missed.append("wrong_actions")
    return missed


def objective(run: Mapping) -> float:
    return (run["routing_accuracy"] + run["hit_at_3"]) / 2


def best_run(runs: Sequence[dict]) -> dict:
    """The best objective among the runs within the limits, or among all if none is."""
    within = [run for run in runs if not run["shortfalls"]]
    return max(within or runs, key=objective)


class Cases:
    """The held-out cases of one split, with the pools they are scored against."""

    def __init__(self, dataset_dir: Path, split: str):
        data = {
            name: read_records(dataset_dir / "data" / f"{name}.jsonl")
            for name in (
                "commands",
                "passages",
                "queries",
                "general",
                "general_paragraphs",
            )
        }
        self.examples = routing_examples(data["commands"])
        self.commands = [c for c in data["commands"] if c["split"] == split]
        self.passages = [p for p in data["passages"] if p["split"] != "train"]
        self.queries = [q for q in data["queries"] if q["split"] == split]
        self.general = [q for q in data["general"] if q["split"] == split]
        self.paragraphs = [p for p in data["general_paragraphs"] if p["split"] == split]


def measure(model: StaticTable, cases: Cases) -> dict:
    """Every score of one model, with its per-case outcomes."""
    commands = routing(model, cases.commands, cases.examples)
    manuals = hit_at_k(model, cases.queries, cases.passages)
    general = general_hit_at_k(model, cases.general, cases.paragraphs)
    negatives = {c["id"] for c in cases.commands if c["negative"]}
    positives = {i: ok for i, ok in commands.outcomes.items() if i not in negatives}

    def by_sector(records: Sequence[dict], outcomes: Mapping[str, bool]) -> dict:
        sectors: dict[str, list[bool]] = {}
        for record in records:
            if record["id"] in outcomes:
                sectors.setdefault(record["sector"], []).append(outcomes[record["id"]])
        return {
            sector: {"cases": len(values), "score": sum(values) / len(values)}
            for sector, values in sorted(sectors.items())
        }

    return {
        "routing_accuracy": commands.accuracy,
        "wrong_actions": commands.wrong_actions,
        "hit_at_3": manuals.hit_rate,
        "general_hit_at_3": general.hit_rate,
        "cases": {
            "commands": len(positives),
            "negatives": len(negatives),
            "queries": len(manuals.outcomes),
            "general": len(general.outcomes),
        },
        "by_sector": {
            "routing_accuracy": by_sector(cases.commands, positives),
            "hit_at_3": by_sector(cases.queries, manuals.outcomes),
        },
        "outcomes": {
            "routing_accuracy": positives,
            "wrong_actions": {i: commands.outcomes[i] for i in sorted(negatives)},
            "hit_at_3": manuals.outcomes,
            "general_hit_at_3": general.outcomes,
        },
    }


def compare(candidate: dict, control: dict) -> dict:
    """Deltas in points with paired 95% intervals, shortfalls and disagreements."""
    deltas = {}
    disagreements = {}
    for name in ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3"):
        ours, theirs = candidate["outcomes"][name], control["outcomes"][name]
        ids = sorted(ours)
        if name != "wrong_actions" and ids:
            difference, low, high = paired_bootstrap(
                [ours[i] for i in ids], [theirs[i] for i in ids]
            )
            deltas[name] = {
                "points": round(100 * difference, 2),
                "low": round(100 * low, 2),
                "high": round(100 * high, 2),
            }
        disagreements[name] = {
            "gained": [i for i in ids if ours[i] and not theirs[i]],
            "lost": [i for i in ids if theirs[i] and not ours[i]],
        }
    return {
        "deltas": deltas,
        "shortfalls": shortfalls(candidate, control),
        "disagreements": disagreements,
    }


def score(
    model_dir: Path, dataset_dir: Path, split: str, control: dict | None = None
) -> dict:
    """Scores one model folder on one split, against the control's scores when given."""
    result = measure(load_model(model_dir), Cases(dataset_dir, split))
    if control is not None:
        result["against_control"] = compare(result, control)
    return result
