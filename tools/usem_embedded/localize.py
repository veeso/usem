"""A release dataset in another language, built from the English one."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from usem_embedded.embed import sha256_file
from usem_embedded.export import BASELINE_TEXTS, write_json
from usem_embedded.languages import DEDICATED
from usem_embedded.pins import (
    SPLIT_REPO,
    SPLIT_REVISION,
    TRANSLATOR_REPO,
    TRANSLATOR_REVISION,
)
from usem_embedded.split import (
    _counts,
    _write_records,
    normalized,
    read_records,
)
from usem_embedded.translate import (
    paragraph_id,
    problems,
    read_translations,
    work_items,
)

__all__ = ["ReviewItem", "localize", "review_items", "review_markdown"]

SPLIT_ORDER = {"test": 0, "validation": 1, "train": 2}
HELD_OUT = ("validation", "test")
REVIEW_KINDS = ("human", "ai")
MISSING_SHOWN = 5


def _join(files: Sequence[Path], language: str) -> dict[str, dict]:
    joined: dict[str, dict] = {}
    for path in files:
        for record in read_translations(path, language):
            joined[record["id"]] = record
    return joined


def localize(
    english: Path,
    translations: Sequence[Path],
    massive: Path,
    language: str,
    out: Path,
    review: Mapping | None = None,
) -> dict:
    """Write the dataset of `language` under `out` and return its manifest.

    Every record keeps its id and split. A train command or passage equal to a held-out
    one after translation leaves the dataset, and so does a record equal to a
    translated baseline text. General English records exist for held-out splits only.
    """
    if review is not None and review.get("kind") not in REVIEW_KINDS:
        raise ValueError(f"review kind must be one of {REVIEW_KINDS}")
    human = review is not None and review["kind"] == "human"
    if language not in DEDICATED:
        raise ValueError(f"unknown language {language!r}")
    locale = DEDICATED[language].massive_locale
    if massive.stem != locale:
        raise ValueError(f"expected MASSIVE locale {locale}, got {massive.stem}")
    utterances = {}
    for row in read_records(massive):
        if row.get("locale") != locale:
            raise ValueError(
                f"expected MASSIVE locale {locale}, got {row.get('locale')}"
            )
        utterances[str(row["id"])] = row["utt"]
    joined = _join(translations, language)
    data = english / "data"
    commands = read_records(data / "commands.jsonl")
    absent = [item.id for item in work_items(english) if item.id not in joined]
    absent += [
        c["id"]
        for c in commands
        if c["source"] == "massive-en" and c["id"].split(":", 1)[1] not in utterances
    ]
    if absent:
        shown = ", ".join(absent[:MISSING_SHOWN])
        raise ValueError(f"{len(absent)} translations are missing, such as {shown}")

    unresolved: Counter[str] = Counter()
    methods: Counter[str] = Counter()

    def translated(record: dict, source_id: str, source_text: str) -> dict:
        if record.get("source") == "massive-en":
            text, method = utterances[record["id"].split(":", 1)[1]], "human"
        else:
            found = joined[source_id]
            text, method = found["text"], found["method"]
            if record["split"] == "train":
                flags = problems(source_text, text, language)
                if not found.get("complete", True):
                    flags.append("incomplete")
                unresolved.update(flags)
        return record | {"text": text, "translation": method}

    def reviewed(record: dict) -> bool:
        return human and record["split"] == "test"

    new_commands = [
        translated(c, c["id"], c["text"]) | {"reviewed": reviewed(c)} for c in commands
    ]
    passages = [
        translated(p, p["id"], p["text"]) for p in read_records(data / "passages.jsonl")
    ]
    queries = [
        translated(q, q["id"], q["text"]) | {"reviewed": reviewed(q)}
        for q in read_records(data / "queries.jsonl")
    ]

    frozen = {
        normalized(joined[f"baseline:{index:02d}"]["text"])
        for index in range(len(BASELINE_TEXTS))
    } - {""}
    dropped = {"duplicates": 0, "frozen": 0}

    def without_frozen(records: list[dict]) -> list[dict]:
        kept = [r for r in records if normalized(r["text"]) not in frozen]
        dropped["frozen"] += len(records) - len(kept)
        return kept

    new_commands = without_frozen(new_commands)
    passages = without_frozen(passages)
    queries = without_frozen(queries)

    first: dict[str, dict] = {}
    for record in sorted(
        new_commands, key=lambda r: (SPLIT_ORDER[r["split"]], r["id"])
    ):
        first.setdefault(normalized(record["text"]), record)
    unique = {id(record) for record in first.values()}
    dropped["duplicates"] += len(new_commands) - len(unique)
    new_commands = [r for r in new_commands if id(r) in unique]

    held_out = {normalized(p["text"]) for p in passages if p["split"] != "train"}
    kept = [
        p
        for p in passages
        if p["split"] != "train" or normalized(p["text"]) not in held_out
    ]
    dropped["duplicates"] += len(passages) - len(kept)
    retained = {p["id"] for p in kept}
    passages = kept
    linked = []
    for query in queries:
        ids = [i for i in query["passage_ids"] if i in retained]
        if ids:
            linked.append(query | {"passage_ids": ids})
        else:
            dropped["duplicates"] += 1
    queries = linked

    general = [
        g
        | {
            "question": joined[g["id"]]["text"],
            "paragraph": joined[paragraph_id(g["paragraph"])]["text"],
            "translation": joined[g["id"]]["method"],
        }
        for g in read_records(data / "general.jsonl")
        if g["split"] in HELD_OUT
    ]
    paragraphs = [
        g
        | {
            "paragraph": joined[paragraph_id(g["paragraph"])]["text"],
            "translation": joined[paragraph_id(g["paragraph"])]["method"],
        }
        for g in read_records(data / "general_paragraphs.jsonl")
        if g["split"] in HELD_OUT
    ]

    tables = {
        "commands": sorted(new_commands, key=lambda r: r["id"]),
        "passages": passages,
        "queries": sorted(queries, key=lambda r: r["id"]),
        "general": sorted(general, key=lambda r: r["id"]),
    }
    files = {}
    for name, records in (tables | {"general_paragraphs": paragraphs}).items():
        _write_records(out / "data" / f"{name}.jsonl", records)
        files[f"data/{name}.jsonl"] = sha256_file(out / "data" / f"{name}.jsonl")
        methods.update([str(r["translation"]) for r in records])

    lock = json.loads((english / "sources.lock.json").read_text(encoding="utf-8"))
    lock["translation"] = {
        "language": language,
        "massive_locale": massive.stem,
        "translator": {"repo": TRANSLATOR_REPO, "revision": TRANSLATOR_REVISION},
    }
    write_json(out / "sources.lock.json", lock)
    write_json(
        out / "baseline.json",
        [joined[f"baseline:{i:02d}"]["text"] for i in range(len(BASELINE_TEXTS))],
    )

    source = json.loads((english / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "salt": source["salt"],
        "scoring": source["scoring"],
        "counts": _counts(tables),
        "files": files,
        "sources_lock_sha256": sha256_file(out / "sources.lock.json"),
        "language": language,
        "source_dataset": {"repo": SPLIT_REPO, "revision": SPLIT_REVISION},
        "translators": dict(sorted(methods.items())),
        "dropped": dropped,
        "unresolved": dict(sorted(unresolved.items())),
        "review": dict(review) if review is not None else None,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


@dataclass(frozen=True)
class ReviewItem:
    """One held-out text to review: its id, kind, English text and translation."""

    id: str
    kind: str
    english: str
    translation: str


def review_items(english: Path, dataset: Path) -> list[ReviewItem]:
    """The `test` texts of a built dataset, in the order a reviewer reads them.

    Authored commands and the baseline texts come first, then held-out queries each
    followed by its passages, then MASSIVE commands, the remaining passages and
    the general retrieval questions and paragraphs.
    """
    tables = ("commands", "passages", "queries", "general")
    original = {
        name: {r["id"]: r for r in read_records(english / "data" / f"{name}.jsonl")}
        for name in tables
    }
    built = {
        name: [
            r
            for r in read_records(dataset / "data" / f"{name}.jsonl")
            if r["split"] == "test"
        ]
        for name in tables
    }
    items: list[ReviewItem] = []

    def commands(source: str, kind: str) -> None:
        items.extend(
            ReviewItem(c["id"], kind, original["commands"][c["id"]]["text"], c["text"])
            for c in built["commands"]
            if c["source"] == source
        )

    commands("authored", "authored command")
    baseline = json.loads((dataset / "baseline.json").read_text(encoding="utf-8"))
    items.extend(
        ReviewItem(f"baseline:{index:02d}", "baseline text", text, baseline[index])
        for index, text in enumerate(BASELINE_TEXTS)
    )
    passages = {p["id"]: p for p in built["passages"]}
    listed: set[str] = set()
    for query in built["queries"]:
        items.append(
            ReviewItem(
                query["id"],
                "query",
                original["queries"][query["id"]]["text"],
                query["text"],
            )
        )
        for passage_id in query["passage_ids"]:
            if passage_id in passages and passage_id not in listed:
                listed.add(passage_id)
                items.append(
                    ReviewItem(
                        passage_id,
                        "passage",
                        original["passages"][passage_id]["text"],
                        passages[passage_id]["text"],
                    )
                )
    commands("massive-en", "massive command")
    items.extend(
        ReviewItem(p["id"], "passage", original["passages"][p["id"]]["text"], p["text"])
        for p in built["passages"]
        if p["id"] not in listed
    )
    items.extend(
        ReviewItem(
            q["id"],
            "general question",
            original["general"][q["id"]]["question"],
            q["question"],
        )
        for q in built["general"]
    )

    # Paragraph records have no ids. localize preserves their order within each split.
    def test_paragraphs(folder: Path) -> list[str]:
        return [
            row["paragraph"]
            for row in read_records(folder / "data/general_paragraphs.jsonl")
            if row["split"] == "test"
        ]

    items.extend(
        ReviewItem(paragraph_id(source), "general paragraph", source, target)
        for source, target in zip(
            test_paragraphs(english), test_paragraphs(dataset), strict=True
        )
    )
    return items


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def review_markdown(english: Path, dataset: Path) -> str:
    """A Markdown file with one table per kind of the `test` texts to review."""
    items = review_items(english, dataset)
    lines = ["# Test split review", ""]
    for kind in dict.fromkeys(item.kind for item in items):
        lines += [
            f"## {kind}",
            "",
            "| id | English | Translation |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| {_cell(i.id)} | {_cell(i.english)} | {_cell(i.translation)} |"
            for i in items
            if i.kind == kind
        ]
        lines.append("")
    return "\n".join(lines)
