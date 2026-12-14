"""Train, score and judge the language editions of one language.

`models` is a folder with one subfolder per input, named as its Hugging Face
repository: `potion-multilingual-128M`, `bert-base-multilingual-uncased` (only its
`tokenizer.json`), `usem-1m-en` and `usem-500k-en`.
"""

import json
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np

from usem_embedded.align import (
    AlignRecipe,
    align_rows,
    load_multilingual,
    parallel_texts,
    pieces_table,
    start_rows,
)
from usem_embedded.embed import (
    ModelError,
    StaticTable,
    embed,
    load_model,
    load_tokenizer,
    sha256_file,
)
from usem_embedded.evaluate import Cases, best_run, compare, measure, shortfalls
from usem_embedded.export import FIXTURE_TEXTS, export_model
from usem_embedded.pins import (
    DIM,
    EDITION_BASELINE_SHA256,
    EDITION_MANIFEST_SHA256,
    ENGLISH_RELEASES,
    MULTILINGUAL_REPO,
    MULTILINGUAL_REVISION,
    PIECES_REPO,
    PIECES_REVISION,
    PIECES_TOKENIZER_SHA256,
    SPLIT_REPO,
    SPLIT_REVISION,
    TRAIN_SEED,
)
from usem_embedded.quantize import decode, encode
from usem_embedded.release import RELEASES
from usem_embedded.sizes import ALIGNMENT_TEXTS, STATS
from usem_embedded.split import domain_texts, report_texts
from usem_embedded.train import Recipe, fine_tune, training_data
from usem_embedded.vocab import build_vocab, write_plan, write_tokenizer

__all__ = [
    "EDITION_SIZES",
    "ENGLISH_LOSS",
    "MAX_LOSS",
    "check_datasets",
    "folder_name",
    "misses",
    "on_cases_of",
    "score_language",
    "train_language",
]

EDITION_SIZES = {"500k": 8_000, "1m": 16_000}
MAX_LOSS = {"500k": 0.03, "1m": 0.02}
ENGLISH_LOSS = 0.05
ALIGN_EPOCHS = (20, 30, 45, 60)
CONTRASTIVE: tuple[Recipe | None, ...] = (
    None,
    Recipe(lr=0.01, epochs=1),
    Recipe(lr=0.01, epochs=3),
)
OUTCOMES = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
ENGLISH_METRICS = ("routing_accuracy", "hit_at_3")
SHOWN_IDS = 5
BASELINE_TEXTS_COUNT = 33
FOLDERS = {
    "multilingual": "potion-multilingual-128M",
    "pieces": "bert-base-multilingual-uncased",
    "1m": "usem-1m-en",
    "500k": "usem-500k-en",
}


def folder_name(language: str, size: str) -> str:
    """The Lab folder of an edition, such as `it-v8k-d64-int8-row`."""
    return f"{language}-v{EDITION_SIZES[size] // 1000}k-d{DIM}-int8-row"


def on_cases_of(scores: Mapping, candidate: Mapping) -> dict:
    """The scores of `scores` over the case ids of `candidate` only.

    Raises `ValueError` when `scores` has no outcome for one of those ids.
    """
    outcomes: dict[str, dict[str, bool]] = {}
    for name in OUTCOMES:
        theirs = scores["outcomes"][name]
        ids = sorted(candidate["outcomes"][name])
        absent = [i for i in ids if i not in theirs]
        if absent:
            raise ValueError(
                f"no {name} outcome for {len(absent)} cases, such as "
                + ", ".join(absent[:SHOWN_IDS])
            )
        outcomes[name] = {i: theirs[i] for i in ids}

    def rate(name: str) -> float:
        return sum(outcomes[name].values()) / max(len(outcomes[name]), 1)

    return {
        "routing_accuracy": rate("routing_accuracy"),
        "wrong_actions": sum(not ok for ok in outcomes["wrong_actions"].values()),
        "hit_at_3": rate("hit_at_3"),
        "general_hit_at_3": rate("general_hit_at_3"),
        "outcomes": outcomes,
    }


def _english_losses(candidate: Mapping, english: Mapping) -> list[str]:
    return [
        name
        for name in ENGLISH_METRICS
        if english[name] - candidate[name] > ENGLISH_LOSS + 1e-9
    ]


def misses(
    candidate: Mapping, reference: Mapping, english: Mapping, size: str
) -> list[str]:
    """What a candidate misses of the release rule on the same cases.

    `reference:<name>` for each limit of `evaluate.shortfalls` against Potion
    multilingual at 64 values, then `english:<name>` for routing or Hit@3 more than
    five points below the English release of its size.
    """
    return [
        f"reference:{name}" for name in shortfalls(candidate, reference, MAX_LOSS[size])
    ] + [f"english:{name}" for name in _english_losses(candidate, english)]


def _check_sums(folder: Path) -> None:
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256_file(folder / name.strip()) != digest:
            raise ModelError(f"checksum mismatch for {folder / name.strip()}")


def check_datasets(english: Path, dataset: Path, language: str) -> None:
    if language not in EDITION_BASELINE_SHA256:
        raise ModelError(f"unknown edition language {language!r}")
    for folder, code in ((dataset, language), (english, "en")):
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("language", "en") != code:
            raise ModelError(f"{path} is not the {code} dataset")
        if sha256_file(path) != EDITION_MANIFEST_SHA256[code]:
            raise ModelError(f"checksum mismatch for {path}")
        files = dict(manifest["files"])
        files["sources.lock.json"] = manifest["sources_lock_sha256"]
        if code != "en":
            files["baseline.json"] = EDITION_BASELINE_SHA256[code]
        for name, digest in files.items():
            if sha256_file(folder / name) != digest:
                raise ModelError(f"checksum mismatch for {folder / name}")


def _english_model(models: Path, size: str) -> StaticTable:
    folder = models / FOLDERS[size]
    _check_sums(folder)
    release = RELEASES[folder.name]
    expected = release.lab.sha256[release.lab_folder]
    return load_model(folder, expected["model.safetensors"], expected["tokenizer.json"])


def _reference(models: Path, dim: int) -> StaticTable:
    return load_multilingual(models / FOLDERS["multilingual"], dim)


def _fixture_texts(dataset: Path) -> tuple[str, ...]:
    baseline = json.loads((dataset / "baseline.json").read_text(encoding="utf-8"))
    return (*baseline, *FIXTURE_TEXTS[BASELINE_TEXTS_COUNT:], *ALIGNMENT_TEXTS)


def _scalars(result: Mapping) -> dict:
    return {
        name: result[name]
        for name in (
            "routing_accuracy",
            "wrong_actions",
            "hit_at_3",
            "general_hit_at_3",
        )
    }


def train_language(
    language: str,
    english: Path,
    dataset: Path,
    models: Path,
    out: Path,
    dataset_revision: str | None = None,
) -> None:
    """Train both editions of `language` and write the chosen folders under `out`.

    For each size there are twelve runs, on the 8,000 or 16,000 entries cut from
    multilingual BERT: alignment for 20, 30, 45 or 60 epochs, then no contrastive step or
    one of one or three epochs. Each is scored on validation as decoded INT8 rows and
    judged with `misses`, and `best_run` chooses. Every run is logged in
    `out/runs.jsonl`.
    """
    check_datasets(english, dataset, language)
    pieces_dir = models / FOLDERS["pieces"]
    if sha256_file(pieces_dir / "tokenizer.json") != PIECES_TOKENIZER_SHA256:
        raise ModelError(f"checksum mismatch for {pieces_dir / 'tokenizer.json'}")
    wide = _reference(models, 256)
    pieces = pieces_table(pieces_dir / "tokenizer.json", wide)
    reference = _reference(models, DIM)
    ours, theirs = parallel_texts(english, dataset)
    targets = embed(_english_model(models, "1m"), ours)
    cases = Cases(dataset, "validation")
    reference_scores = measure(reference, cases)
    english_cases = Cases(english, "validation")
    english_scores = {
        size: measure(_english_model(models, size), english_cases)
        for size in EDITION_SIZES
    }
    train = domain_texts(dataset)
    reports = report_texts(dataset)
    texts = _fixture_texts(dataset)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    kept = [
        line
        for line in (
            log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        )
        if json.loads(line)["language"] != language
    ]
    lines = list(kept)
    for size, vocabulary in EDITION_SIZES.items():
        plan = build_vocab(pieces, train, vocabulary, reports, english_filler=True)
        with tempfile.TemporaryDirectory() as scratch:
            tokenizer_json = Path(scratch) / "tokenizer.json"
            write_tokenizer(plan, pieces_dir / "tokenizer.json", tokenizer_json)
            tokenizer, unk_id = load_tokenizer(tokenizer_json)
            recipe = AlignRecipe()
            start = start_rows(
                plan, pieces, tokenizer_json, theirs, targets, recipe.ridge
            )
            runs: list[dict] = []
            tables: dict[str, np.ndarray] = {}
            for epochs in ALIGN_EPOCHS:
                align = AlignRecipe(epochs=epochs)
                aligned = align_rows(tokenizer_json, start, theirs, targets, align)
                for contrastive in CONTRASTIVE:
                    rows = aligned
                    if contrastive is not None:
                        rows = fine_tune(
                            tokenizer_json,
                            aligned,
                            training_data(dataset, contrastive),
                            contrastive,
                            Path(scratch),
                        )
                    stored = decode(encode(rows, "int8-row"))
                    result = measure(StaticTable(tokenizer, stored, unk_id), cases)
                    name = f"align{epochs}-" + (
                        "none" if contrastive is None else f"c{contrastive.epochs}"
                    )
                    run = {
                        "language": language,
                        "size": size,
                        "run": name,
                        "alignment": asdict(align),
                        "contrastive": asdict(contrastive) if contrastive else None,
                        **_scalars(result),
                        "shortfalls": misses(
                            result,
                            reference_scores,
                            on_cases_of(english_scores[size], result),
                            size,
                        ),
                    }
                    runs.append(run)
                    tables[name] = stored
                    lines.append(json.dumps(run, ensure_ascii=False, sort_keys=True))
            chosen = best_run(runs)
            record = {
                "language": language,
                "size": size,
                "vocabulary": {key: plan.stats[key] for key in (*STATS, "alphabet")},
                "chosen": chosen,
                "seed": TRAIN_SEED,
                "sources": {
                    "pieces": {"repo": PIECES_REPO, "revision": PIECES_REVISION},
                    "starting_rows": {
                        "repo": MULTILINGUAL_REPO,
                        "revision": MULTILINGUAL_REVISION,
                    },
                    "alignment_target": dict(
                        zip(("repo", "revision"), ENGLISH_RELEASES["1m"], strict=True)
                    ),
                    "english_corpus": {"repo": SPLIT_REPO, "revision": SPLIT_REVISION},
                    "dataset": {
                        "repo": f"veeso/usem-corpus-{language}",
                        "revision": dataset_revision,
                        "manifest_sha256": sha256_file(dataset / "manifest.json"),
                    },
                },
            }
            folder = out / folder_name(language, size)
            export_model(tokenizer_json, tables[chosen["run"]], record, folder, texts)
            write_plan(plan, folder / "plan.json")
    log.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _entry(
    candidate: dict, reference64: dict, reference256: dict, english: dict, size: str
) -> dict:
    return {
        "candidate": candidate,
        "reference_d64": reference64,
        "reference_d256": reference256,
        "english": english,
        "against_reference_d64": compare(candidate, reference64)
        | {"shortfalls": shortfalls(candidate, reference64, MAX_LOSS[size])},
        "against_reference_d256": compare(candidate, reference256)
        | {"shortfalls": shortfalls(candidate, reference256, MAX_LOSS[size])},
        "against_english": compare(candidate, english)
        | {"shortfalls": _english_losses(candidate, english)},
        "misses": misses(candidate, reference64, english, size),
    }


def score_language(
    language: str, english: Path, dataset: Path, models: Path, lab: Path, split: str
) -> dict:
    """Score both editions of `language` on one split, with their references."""
    check_datasets(english, dataset, language)
    cases = Cases(dataset, split)
    english_cases = Cases(english, split)
    reference64 = measure(_reference(models, DIM), cases)
    reference256 = measure(_reference(models, 256), cases)
    sizes = {}
    for size in EDITION_SIZES:
        candidate = measure(load_model(lab / folder_name(language, size)), cases)
        english_scores = measure(_english_model(models, size), english_cases)
        sizes[size] = _entry(
            candidate,
            reference64,
            reference256,
            on_cases_of(english_scores, candidate),
            size,
        )
    return {"split": split, "language": language, "sizes": sizes}
