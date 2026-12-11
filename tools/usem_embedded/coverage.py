"""What a vocabulary loses: unknown pieces, split words, identifiers and unseen names."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from usem_embedded.embed import StaticTable
from usem_embedded.passages import RESERVED_DOCUMENTS
from usem_embedded.split import read_records
from usem_embedded.vocab import Pieces, coverage, word_counts

SPLITS = ("train", "validation", "test")
METRICS = ("routing_accuracy", "hit_at_3")


def is_identifier(word: str) -> bool:
    """A word with an ASCII digit and a letter, such as `gpio12` or `8n1`."""
    return any(c in "0123456789" for c in word) and any(c.isalpha() for c in word)


def reserved_names(families_yaml: Path) -> frozenset[str]:
    """Every value under the `reserved` slots of an intent, lowercased."""
    spec = yaml.safe_load(families_yaml.read_text(encoding="utf-8"))
    return frozenset(
        value.lower()
        for intent in spec["intents"]
        for values in intent.get("reserved", {}).values()
        for value in values
    )


def heldout_texts(dataset: Path, split: str) -> list[str]:
    """The text of every command (negatives included), passage and query of a split."""
    return [
        record["text"]
        for name in ("commands", "passages", "queries")
        for record in read_records(dataset / "data" / f"{name}.jsonl")
        if record["split"] == split
    ]


def _words(model: StaticTable, text: str) -> list[str]:
    """The words of a text in order, as the model's tokenizer splits them."""
    normalized = model.tokenizer.normalizer.normalize_str(text)
    return [w for w, _ in model.tokenizer.pre_tokenizer.pre_tokenize_str(normalized)]


def _contains(words: Sequence[str], phrase: Sequence[str]) -> bool:
    size = len(phrase)
    return bool(size) and any(
        list(words[i : i + size]) == list(phrase) for i in range(len(words) - size + 1)
    )


def _heldout_identifiers(dataset: Path, model: StaticTable) -> list[str]:
    """Identifier words of validation and test that train never has, sorted."""
    seen = word_counts(model, heldout_texts(dataset, "train"))
    later = word_counts(
        model, [t for split in SPLITS[1:] for t in heldout_texts(dataset, split)]
    )
    return sorted(w for w in later if is_identifier(w) and w not in seen)


def text_sets(
    dataset: Path, families_yaml: Path, model: StaticTable
) -> dict[str, list[str]]:
    """The texts that coverage is measured on, by name."""
    general = read_records(dataset / "data" / "general.jsonl")
    return {
        **{split: heldout_texts(dataset, split) for split in SPLITS},
        "squad": [r[key] for r in general for key in ("question", "paragraph")],
        "identifiers": _heldout_identifiers(dataset, model),
        "names": sorted(reserved_names(families_yaml)),
    }


def text_coverage(model: StaticTable, texts: Sequence[str]) -> dict:
    """`vocab.coverage`, plus the pieces of a whole text before the 512 piece cut."""
    result = coverage(word_counts(model, texts), Pieces(model.tokenizer.model))
    lengths = sorted(
        len(model.tokenizer.encode(text, add_special_tokens=False).ids)
        for text in texts
    )
    if lengths:
        p95 = lengths[max(math.ceil(0.95 * len(lengths)) - 1, 0)]
        result["pieces_per_text"] = round(sum(lengths) / len(lengths), 4)
        result["pieces_per_text_p95"] = p95
    return result


def _lost(model: StaticTable, reference: StaticTable, words: Counter) -> list[dict]:
    ours, theirs = Pieces(model.tokenizer.model), Pieces(reference.tokenizer.model)
    return [
        {"word": word, "count": count, "pieces": list(ours(word))}
        for word, count in sorted(words.items(), key=lambda item: (-item[1], item[0]))
        if len(theirs(word)) == 1 and len(ours(word)) >= 2
    ]


def split_words(
    model: StaticTable, reference: StaticTable, words: Counter, limit: int = 50
) -> list[dict]:
    """The `limit` most frequent words that are one piece in `reference` and two or
    more in `model`."""
    return _lost(model, reference, words)[:limit]


def count_split_words(
    model: StaticTable, reference: StaticTable, words: Counter
) -> int:
    """How many distinct words `split_words` could list, without its limit."""
    return len(_lost(model, reference, words))


def case_subsets(
    dataset: Path, split: str, families_yaml: Path, model: StaticTable
) -> dict[str, set[str]]:
    """The case ids of one split that hold unseen names, new identifiers or documents."""
    names = [_words(model, name) for name in reserved_names(families_yaml)]
    identifiers = set(_heldout_identifiers(dataset, model))
    data = {
        name: [
            r
            for r in read_records(dataset / "data" / f"{name}.jsonl")
            if r["split"] == split
        ]
        for name in ("commands", "queries")
    }
    documents = {
        p["id"]: p["document"]
        for p in read_records(dataset / "data" / "passages.jsonl")
    }

    def has_identifier(record: dict) -> bool:
        return bool(identifiers & set(_words(model, record["text"])))

    return {
        "unseen_names": {
            c["id"]
            for c in data["commands"]
            if any(_contains(_words(model, c["text"]), name) for name in names)
        },
        "identifiers": {
            r["id"] for r in (*data["commands"], *data["queries"]) if has_identifier(r)
        },
        "reserved_documents": {
            q["id"]
            for q in data["queries"]
            if q["passage_ids"]
            and all(documents[p] in RESERVED_DOCUMENTS for p in q["passage_ids"])
        },
    }


def subset_scores(result: Mapping, subsets: Mapping[str, set[str]]) -> dict:
    """The routing and Hit@3 outcomes of `result` that fall in each subset."""
    scores: dict[str, dict] = {}
    for name, ids in subsets.items():
        scores[name] = {}
        for metric in METRICS:
            outcomes = [ok for i, ok in result["outcomes"][metric].items() if i in ids]
            scores[name][metric] = {
                "cases": len(outcomes),
                "score": sum(outcomes) / len(outcomes) if outcomes else None,
            }
    return scores
