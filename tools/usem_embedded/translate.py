"""The translation work list, the checks of a translation and the resumable run."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from usem_embedded.export import BASELINE_TEXTS
from usem_embedded.languages import DEDICATED
from usem_embedded.pins import (
    EDITION_MACHINE_SHA256,
    TRANSLATOR_REPO,
    TRANSLATOR_REVISION,
)
from usem_embedded.split import read_records

__all__ = [
    "MACHINE_METHOD",
    "Translation",
    "WorkItem",
    "check_translations",
    "identifiers",
    "madlad",
    "paragraph_id",
    "problems",
    "read_translations",
    "run_machine",
    "work_items",
]

MACHINE_METHOD = "madlad400-3b-mt"
MAX_NEW_TOKENS = 384
HELD_OUT = ("validation", "test")
TRADITIONAL = "這個們為時會來對說國學過還進麼開關電點燈請設機應無與經間門車長東馬麗讀寫"
# An ASCII run holds letters, digits, `_` and inner `-`. Python counts a Chinese
# character as a word character, so `\b` would miss `用GPIO21连接`.
_RUN = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")
# Ordinals, decades and number-word compounds such as `19th`, `1950s`, `mid-1930s`,
# `18th-century` and `10-county` are words that a translation writes its own way.
_NUMERAL_WORD = re.compile(
    r"\d+(?:st|nd|rd|th|s)?(?:-[A-Za-z]+)*"
    r"|[A-Za-z]+-\d+(?:st|nd|rd|th|s)(?:-[A-Za-z]+)*"
)
_LONG_SOURCE = 40
_LENGTH_RATIO = {"zh": (0.15, 1.2)}
_DEFAULT_RATIO = (0.4, 2.5)
_UNTRANSLATED_WORDS = 4


@dataclass(frozen=True)
class WorkItem:
    """One text to translate, under the id of the record that holds it."""

    id: str
    method: Literal["machine", "authored"]
    split: str
    text: str


@dataclass(frozen=True)
class Translation:
    """A translated text. `complete` is false when generation hit the token limit."""

    text: str
    complete: bool


def paragraph_id(text: str) -> str:
    """The id of a general paragraph, which the dataset keys by its text."""
    return "paragraph:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def work_items(english: Path) -> list[WorkItem]:
    """Every text of the English dataset that needs a new translation.

    Passages and heading queries are machine translated in every split. General
    records are scored only on held-out splits, so train ones are left out. MASSIVE
    commands are not items, because their translations already exist.
    """
    data = english / "data"
    items = [
        WorkItem(record["id"], "authored", record["split"], record["text"])
        for record in read_records(data / "commands.jsonl")
        if record["source"] == "authored"
    ]
    items += [
        WorkItem(
            record["id"],
            "machine" if record["origin"] == "heading" else "authored",
            record["split"],
            record["text"],
        )
        for record in read_records(data / "queries.jsonl")
    ]
    items += [
        WorkItem(record["id"], "machine", record["split"], record["text"])
        for record in read_records(data / "passages.jsonl")
    ]
    paragraphs: dict[str, WorkItem] = {}
    for record in read_records(data / "general.jsonl"):
        if record["split"] in HELD_OUT:
            items.append(
                WorkItem(record["id"], "machine", record["split"], record["question"])
            )
    for name in ("general", "general_paragraphs"):
        for record in read_records(data / f"{name}.jsonl"):
            if record["split"] in HELD_OUT:
                text = record["paragraph"]
                paragraphs.setdefault(
                    paragraph_id(text),
                    WorkItem(paragraph_id(text), "machine", record["split"], text),
                )
    items += paragraphs.values()
    items += [
        WorkItem(f"baseline:{index:02d}", "authored", "test", text)
        for index, text in enumerate(BASELINE_TEXTS)
    ]
    return items


def identifiers(text: str) -> set[str]:
    """Names a translation must keep: runs with a `_`, or with a letter and a digit."""
    return {
        run
        for run in _RUN.findall(text)
        if not _NUMERAL_WORD.fullmatch(run)
        and (
            "_" in run
            or (any(c.isalpha() for c in run) and any(c.isdigit() for c in run))
        )
    }


def _parts(text: str) -> set[str]:
    """Every run of `text` and every hyphen-joined stretch inside a run, lowercased.

    German joins names to words with a hyphen (`ESP32-Chip`), which is correct
    writing: the name is still there as a whole piece of the compound.
    """
    parts = set()
    for run in _RUN.findall(text):
        pieces = run.lower().split("-")
        for start in range(len(pieces)):
            for end in range(start + 1, len(pieces) + 1):
                parts.add("-".join(pieces[start:end]))
    return parts


def problems(source: str, translation: str, language: str) -> list[str]:
    """What is wrong with a translation, from `empty`, `identifiers`, `length`,
    `untranslated` and `traditional`."""
    if not translation.strip():
        return [] if not source.strip() else ["empty"]
    found = []
    kept = _parts(translation)
    if not {name.lower() for name in identifiers(source)} <= kept:
        found.append("identifiers")
    if len(source) >= _LONG_SOURCE:
        low, high = _LENGTH_RATIO.get(language, _DEFAULT_RATIO)
        if not low <= len(translation) / len(source) <= high:
            found.append("length")
    if (
        len(source.split()) >= _UNTRANSLATED_WORDS
        and translation.lower() == source.lower()
    ):
        found.append("untranslated")
    if language == "zh" and any(char in TRADITIONAL for char in translation):
        found.append("traditional")
    return found


def read_translations(
    path: Path, language: str, *, checkpoint: bool = False
) -> list[dict]:
    """Only a resumable checkpoint may be missing or end in a partial record."""
    if checkpoint and not path.exists():
        return []
    data = path.read_bytes()
    legacy = hashlib.sha256(data).hexdigest() == EDITION_MACHINE_SHA256.get(language)
    lines = data.split(b"\n")
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not checkpoint or index != len(lines) - 1:
                raise
            continue
        if checkpoint or record.get("method") == MACHINE_METHOD or "language" in record:
            target = record.get("language", language if legacy else None)
            if target != language:
                raise ValueError(
                    f"{path}: expected translation language {language}, got {target}"
                )
        records.append(record)
    return records


def run_machine(
    items: Sequence[WorkItem],
    language: str,
    out: Path,
    translate: Callable[[Sequence[str]], list[Translation]],
    batch: int = 32,
) -> None:
    """Translate the machine items, shortest first, and append each batch to `out`.

    Running it again continues: finished ids are skipped, and a line cut by an
    interruption is removed first.
    """
    if language not in DEDICATED:
        raise ValueError(f"unknown language {language!r}")
    done = read_translations(out, language, checkpoint=True)
    seen = {record["id"] for record in done}
    todo = sorted(
        (i for i in items if i.method == "machine" and i.id not in seen),
        key=lambda item: len(item.text),
    )
    # A complete v1 checkpoint can stay byte-identical to the published file.
    if not todo and done and "language" not in done[0]:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(
            json.dumps(r | {"language": language}, ensure_ascii=False) + "\n"
            for r in done
        ),
        encoding="utf-8",
    )
    with out.open("a", encoding="utf-8") as file:
        for start in range(0, len(todo), batch):
            chunk = todo[start : start + batch]
            results = translate([item.text for item in chunk])
            if len(results) != len(chunk):
                raise ValueError("the translator returned a different number of texts")
            for item, result in zip(chunk, results, strict=True):
                record = {
                    "id": item.id,
                    "text": result.text,
                    "method": MACHINE_METHOD,
                    "language": language,
                    "complete": result.complete,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()


def madlad(language: str) -> Callable[[Sequence[str]], list[Translation]]:
    """The pinned MADLAD-400 translator, greedy, in half precision on the GPU."""
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    tag = DEDICATED[language].translator_tag
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        TRANSLATOR_REPO, revision=TRANSLATOR_REVISION
    )
    if tokenizer is None:
        raise RuntimeError("the translator has no tokenizer")
    model = T5ForConditionalGeneration.from_pretrained(
        TRANSLATOR_REPO, revision=TRANSLATOR_REVISION, torch_dtype=torch.float16
    )
    model = model.to(device).eval()

    def translate(texts: Sequence[str]) -> list[Translation]:
        inputs = tokenizer(
            [f"{tag} {text}" for text in texts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1
            )
        complete = (generated == tokenizer.eos_token_id).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [
            Translation(text.strip(), done)
            for text, done in zip(decoded, complete, strict=True)
        ]

    return translate


def check_translations(
    items: Iterable[WorkItem], language: str, files: Sequence[Path]
) -> tuple[list[dict], dict[str, dict]]:
    """Join the files, later ones winning, and list every item still not usable.

    Returns the flagged items as `{"id", "split", "text", "problems"}` and the
    winning translation of each id.
    """
    joined: dict[str, dict] = {}
    for path in files:
        for record in read_translations(path, language):
            joined[record["id"]] = record
    flagged = []
    for item in items:
        record = joined.get(item.id)
        if record is None:
            found = ["missing"]
        elif not record.get("complete", True):
            found = ["incomplete"]
        else:
            found = problems(item.text, record["text"], language)
        if found:
            flagged.append(
                {
                    "id": item.id,
                    "split": item.split,
                    "text": item.text,
                    "problems": found,
                }
            )
    return flagged, joined


def count_problems(flagged: Iterable[Mapping]) -> dict[str, Counter]:
    """How many items of each split have each problem."""
    counts: dict[str, Counter] = {}
    for item in flagged:
        counts.setdefault(item["split"], Counter()).update(item["problems"])
    return counts
