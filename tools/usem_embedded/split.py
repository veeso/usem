"""The grouped deterministic split and its manifest."""

import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from usem_embedded.commands import expand_families, massive_commands
from usem_embedded.embed import sha256_file
from usem_embedded.export import BASELINE_TEXTS, write_json
from usem_embedded.groups import assign_split, stable_hash
from usem_embedded.passages import EXCLUDED_PATHS, RESERVED_DOCUMENTS, to_passages
from usem_embedded.pins import (
    MIN_KNOWN_TOKEN_RATIO,
    MIN_MARGIN,
    MIN_SIMILARITY,
    POTION_REPO,
    POTION_REVISION,
    POTION_TOKENIZER_SHA256,
    SAMPLE_SEED,
    SPLIT_SALT,
)
from usem_embedded.sources import SOURCES, Source, write_lock

__all__ = [
    "assign_split",
    "build_dataset",
    "domain_texts",
    "read_records",
    "report_texts",
]

SECTOR_PASSAGE_CAP = 5_000
GENERAL_QUESTIONS = 1_000
ROUTING_EXAMPLES = 8
SPLITS = ("train", "validation", "test")


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


_FROZEN = {normalized(text) for text in BASELINE_TEXTS} - {""}
# Long baseline sentences must not hide inside a passage either.
_FROZEN_SENTENCES = tuple(text for text in _FROZEN if len(text.split()) >= 8)


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _write_records(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (
        json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records
    )
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def _potion_tokenizer() -> Tokenizer:
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(POTION_REPO, "tokenizer.json", revision=POTION_REVISION)
    )
    if sha256_file(path) != POTION_TOKENIZER_SHA256:
        raise ValueError("Potion tokenizer checksum mismatch")
    return Tokenizer.from_file(str(path))


class _Filter:
    """Drops frozen baseline texts, duplicates and reserved names outside test."""

    def __init__(self, reserved: Iterable[str]):
        names = "|".join(sorted(re.escape(normalized(value)) for value in reserved))
        self.reserved = re.compile(rf"(?<!\w)({names})(?!\w)" if names else r"(?!)")
        self.excluded = {"frozen": 0, "reserved": 0, "duplicates": 0}

    def __call__(self, records: Iterable[dict]) -> list[dict]:
        seen: set[str] = set()
        kept = []
        for record in records:
            text = normalized(record["text"])
            if text in _FROZEN or any(
                sentence in text for sentence in _FROZEN_SENTENCES
            ):
                self.excluded["frozen"] += 1
            elif record["split"] != "test" and self.reserved.search(text):
                self.excluded["reserved"] += 1
            elif text in seen:
                self.excluded["duplicates"] += 1
            else:
                seen.add(text)
                kept.append(record)
        return kept


def _documents(source: Source, folder: Path) -> list[tuple[Path, str]]:
    found = set()
    for pattern in source.include or ("/*.pdf",):
        found.update(
            path for path in folder.glob(pattern.lstrip("/")) if path.is_file()
        )
    documents = []
    for path in sorted(found):
        relative = path.relative_to(folder).as_posix()
        if path.suffix in {".rst", ".md", ".pdf"} and not relative.startswith(
            EXCLUDED_PATHS.get(source.name, ())
        ):
            documents.append((path, relative))
    return documents


def _cap_sectors(passages: list[dict]) -> list[dict]:
    """At most `SECTOR_PASSAGE_CAP` passages per sector, taking whole documents."""
    documents: dict[str, list[dict]] = {}
    for passage in passages:
        documents.setdefault(passage["document"], []).append(passage)
    order = sorted(
        documents,
        key=lambda name: (name not in RESERVED_DOCUMENTS, stable_hash(f"cap:{name}")),
    )
    counts: dict[str, int] = {}
    kept = []
    for name in order:
        sector = documents[name][0]["sector"]
        if counts.get(sector, 0) + len(documents[name]) <= SECTOR_PASSAGE_CAP:
            counts[sector] = counts.get(sector, 0) + len(documents[name])
            kept.extend(documents[name])
    return kept


def _general(path: Path) -> tuple[list[dict], list[dict]]:
    """SQuAD questions grouped by title, with every paragraph of the sampled titles."""
    import pyarrow.parquet as pq

    rows = sorted(pq.read_table(path).to_pylist(), key=lambda row: row["id"])
    sample = random.Random(SAMPLE_SEED).sample(rows, min(GENERAL_QUESTIONS, len(rows)))
    questions = [
        {
            "id": row["id"],
            "question": row["question"],
            "paragraph": row["context"],
            "title": row["title"],
            "split": assign_split(f"squad:{row['title']}"),
        }
        for row in sample
    ]
    titles = {row["title"] for row in sample}
    paragraphs = sorted(
        {(row["title"], row["context"]) for row in rows if row["title"] in titles}
    )
    return sorted(questions, key=lambda record: record["id"]), [
        {"title": title, "paragraph": text, "split": assign_split(f"squad:{title}")}
        for title, text in paragraphs
    ]


def _queries(passages: list[dict], drafted: Path, reviewed: bool) -> list[dict]:
    sections: dict[tuple, list[dict]] = {}
    for passage in passages:
        if passage["split"] == "train" and passage["section_path"]:
            key = (passage["document"], *passage["section_path"])
            sections.setdefault(key, []).append(passage)
    queries: list[dict] = [
        {
            "id": f"heading:{members[0]['id']}",
            "text": " ".join(members[0]["section_path"]),
            "passage_ids": [passage["id"] for passage in members],
            "sector": members[0]["sector"],
            "group": members[0]["document"],
            "split": "train",
            "origin": "heading",
            "reviewed": False,
        }
        for members in sections.values()
    ]
    queries = [q for q in queries if normalized(q["text"]) not in _FROZEN]
    if not drafted.exists():
        return queries
    by_id = {passage["id"]: passage for passage in passages}
    for entry in read_records(drafted):
        missing = [i for i in entry["passage_ids"] if i not in by_id]
        if missing:
            raise ValueError(
                f"drafted query {entry['text']!r} names unknown passages {missing}"
            )
        members = [by_id[i] for i in entry["passage_ids"]]
        splits = {passage["split"] for passage in members}
        if len(splits) != 1 or "train" in splits:
            raise ValueError(
                f"drafted query {entry['text']!r} is not held out: {splits}"
            )
        digest = stable_hash(entry["text"] + "".join(entry["passage_ids"]))
        queries.append(
            {
                "id": f"drafted:{digest:08x}",
                "text": entry["text"],
                "passage_ids": entry["passage_ids"],
                "sector": members[0]["sector"],
                "group": members[0]["document"],
                "split": members[0]["split"],
                "origin": "drafted",
                "reviewed": reviewed and members[0]["split"] == "test",
            }
        )
    return queries


def _counts(data: dict[str, list[dict]]) -> dict:
    counts: dict = {split: {} for split in SPLITS}
    for name, records in data.items():
        for record in records:
            kind = "negatives" if record.get("negative") else name
            sector = record.get("sector", "general")
            by_sector = counts[record["split"]].setdefault(kind, {})
            by_sector[sector] = by_sector.get(sector, 0) + 1
    return counts


def build_dataset(
    sources_dir: Path,
    authored_dir: Path,
    out: Path,
    sources: Sequence[Source] = SOURCES,
    tokenizer: Tokenizer | None = None,
) -> dict:
    """Writes `data/*.jsonl`, the source lock and `manifest.json`."""
    tokenizer = tokenizer or _potion_tokenizer()
    families = authored_dir / "families.yaml"
    spec = yaml.safe_load(families.read_text(encoding="utf-8"))
    keep = _Filter(
        value
        for intent in spec["intents"]
        for values in intent.get("reserved", {}).values()
        for value in values
    )
    review = authored_dir / "review.json"
    reviewed_on = (
        json.loads(review.read_text())["reviewed_on"] if review.exists() else None
    )

    commands = expand_families(families)
    passages: list[dict] = []
    general: list[dict] = []
    paragraphs: list[dict] = []
    for source in sources:
        folder = sources_dir / source.name
        if source.name == "massive-en":
            commands += massive_commands(folder / source.include[0])
        elif source.name == "squad-dev":
            general, paragraphs = _general(folder / source.include[0])
        else:
            for path, relative in _documents(source, folder):
                passages += to_passages(path, source, tokenizer, relative)
    passages = _cap_sectors(sorted(passages, key=lambda record: record["id"]))
    for passage in passages:
        document = passage["document"]
        passage["split"] = (
            "test" if document in RESERVED_DOCUMENTS else assign_split(document)
        )
    passages = keep(sorted(passages, key=lambda record: record["id"]))
    commands = keep(commands)
    for command in commands:
        command["reviewed"] = reviewed_on is not None and command["split"] == "test"
    queries = _queries(
        passages, authored_dir / "queries.jsonl", reviewed_on is not None
    )

    data = {
        "commands": sorted(commands, key=lambda record: record["id"]),
        "passages": passages,
        "queries": sorted(queries, key=lambda record: record["id"]),
        "general": general,
    }
    files = {}
    for name, records in (data | {"general_paragraphs": paragraphs}).items():
        _write_records(out / "data" / f"{name}.jsonl", records)
        files[f"data/{name}.jsonl"] = sha256_file(out / "data" / f"{name}.jsonl")
    write_lock(sources, out / "sources.lock.json")
    manifest = {
        "salt": SPLIT_SALT,
        "sources_lock_sha256": sha256_file(out / "sources.lock.json"),
        "counts": _counts(data),
        "files": files,
        "scoring": {
            "k": 3,
            "min_similarity": MIN_SIMILARITY,
            "min_margin": MIN_MARGIN,
            "min_known_token_ratio": MIN_KNOWN_TOKEN_RATIO,
            "routing_examples_per_intent": ROUTING_EXAMPLES,
        },
        "excluded_frozen": keep.excluded["frozen"],
        "excluded_reserved": keep.excluded["reserved"],
        "excluded_duplicates": keep.excluded["duplicates"],
        "reviewed_on": reviewed_on,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def domain_texts(dataset: Path, split: str = "train") -> dict[str, list[str]]:
    """The embedded text of one split by sector: positives, passages and headings.

    Negative commands and general-English records are never part of it.
    """
    texts: dict[str, list[str]] = {}
    for name in ("commands", "passages", "queries"):
        for record in read_records(dataset / "data" / f"{name}.jsonl"):
            heading = record.get("origin", "heading") == "heading"
            if record["split"] == split and not record.get("negative") and heading:
                texts.setdefault(record["sector"], []).append(record["text"])
    return texts


def report_texts(dataset: Path) -> dict[str, list[str]]:
    """Texts whose coverage is measured and never ranks a token."""
    validation = domain_texts(dataset, "validation")
    general = read_records(dataset / "data" / "general.jsonl")
    return {
        "validation": [text for texts in validation.values() for text in texts],
        "squad": [
            record[key] for record in general for key in ("question", "paragraph")
        ],
    }
