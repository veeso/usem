"""Names, build and checks of the published µSEM releases.

A release is a folder of six model files, a manifest and `SHA256SUMS`, copied byte for
byte from a pinned Lab folder. Nothing is trained or scored again: the recorded scores
of the Lab and of the Potion control are only compared.
"""

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from usem_embedded.embed import ModelError, embed, encode_ids, load_model, sha256_file
from usem_embedded.evaluate import compare, shortfalls
from usem_embedded.export import write_json
from usem_embedded.image import breakdown
from usem_embedded.pins import (
    EDITION_DATASETS,
    EDITION_LAB_REPO,
    EDITION_LAB_REVISION,
    EDITION_LAB_SHA256,
    EDITION_MODELS,
    ENGLISH_RELEASES,
    MULTILINGUAL_DATASET,
    MULTILINGUAL_LAB_REPO,
    MULTILINGUAL_LAB_REVISION,
    MULTILINGUAL_LAB_SHA256,
    MULTILINGUAL_REPO,
    MULTILINGUAL_REVISION,
    PACKER_REPO,
    PACKER_REVISION,
    PIECES_REPO,
    PIECES_REVISION,
    POTION_REPO,
    POTION_REVISION,
    REFERENCE_FOLDER,
    REFERENCE_REPO,
    REFERENCE_REVISION,
    SHAPES_LAB_REPO,
    SHAPES_LAB_REVISION,
    SHAPES_LAB_SHA256,
    SPLIT_REPO,
    SPLIT_REVISION,
)
from usem_embedded.sizes import check_image

SIZES = ("500k", "1m")
LANGUAGES = ("en", "it", "fr", "de", "zh", "es", "multilingual")
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "packed.bin",
    "recipe.json",
    "reference.json",
    "tokenizer.json",
)
# Largest difference of a fixture component between the host and the release.
TOLERANCE = 1e-5
# The Potion 2M control in the scores of the #88 Lab.
POTION_CONTROL = "c0-potion-base-2M"
METRICS = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")


@dataclass(frozen=True)
class LabSource:
    """A pinned Lab, the data its releases were split from, and what they derive from."""

    repo: str
    revision: str
    # Lab folder to file name to SHA-256.
    sha256: Mapping[str, Mapping[str, str]]
    # Repository and revision of the dataset the scores come from.
    dataset: tuple[str, str]
    # Source name to {"repo", "revision"}, copied into the manifest as they are.
    parents: Mapping[str, Mapping[str, str]]


SHAPES_LAB = LabSource(
    repo=SHAPES_LAB_REPO,
    revision=SHAPES_LAB_REVISION,
    sha256=SHAPES_LAB_SHA256,
    dataset=(SPLIT_REPO, SPLIT_REVISION),
    parents={
        "potion": {"repo": POTION_REPO, "revision": POTION_REVISION},
        "reference": {
            "repo": REFERENCE_REPO,
            "revision": REFERENCE_REVISION,
            "folder": REFERENCE_FOLDER,
        },
    },
)


@dataclass(frozen=True)
class Release:
    """The Lab folder a release is copied from, and the limits it is judged by."""

    lab_folder: str
    control: str
    max_loss: float
    max_packed_bytes: int
    lab: LabSource = SHAPES_LAB


RELEASES: dict[str, Release] = {
    "usem-500k-en": Release(
        "v8k-d64-copied-start-int8-row",
        "v16k-d32-pca-trained-int8-row",
        0.03,
        1_000_000,
    ),
    "usem-1m-en": Release(
        "v16k-d64-copied-start-int8-row",
        "v8k-d128-widened-trained-int8-row",
        0.02,
        1_500_000,
    ),
}

EDITION_LANGUAGES = ("it", "fr", "de", "zh", "es")
EDITION_FOLDERS = {"500k": "v8k", "1m": "v16k"}
EDITION_CEILINGS = {"500k": 1_000_000, "1m": 1_500_000}
EDITION_LOSSES = {"500k": 0.03, "1m": 0.02}


def _edition_source(language: str) -> LabSource:
    english_repo, english_revision = ENGLISH_RELEASES["1m"]
    return LabSource(
        repo=EDITION_LAB_REPO,
        revision=EDITION_LAB_REVISION,
        sha256=EDITION_LAB_SHA256,
        dataset=EDITION_DATASETS[language],
        parents={
            "pieces": {"repo": PIECES_REPO, "revision": PIECES_REVISION},
            "starting_rows": {
                "repo": MULTILINGUAL_REPO,
                "revision": MULTILINGUAL_REVISION,
            },
            "alignment_target": {
                "repo": english_repo,
                "revision": english_revision,
            },
            "english_corpus": {"repo": SPLIT_REPO, "revision": SPLIT_REVISION},
        },
    )


RELEASES.update(
    {
        f"usem-{size}-{language}": Release(
            f"{language}-{EDITION_FOLDERS[size]}-d64-int8-row",
            "",
            EDITION_LOSSES[size],
            EDITION_CEILINGS[size],
            _edition_source(language),
        )
        for language in EDITION_LANGUAGES
        for size in SIZES
    }
)


# The size names the editions that were combined. These ceilings only guard against a
# wrong file: the image of the 1M holds 2,781,184 weights and their vocabularies.
MULTILINGUAL_CEILINGS = {"500k": 2_500_000, "1m": 4_000_000}


def _multilingual_source() -> LabSource:
    """The Lab of the multilingual models, whose parents are the twelve editions."""
    parents = {}
    for size in SIZES:
        for language in ("en", *EDITION_LANGUAGES):
            name = f"usem-{size}-{language}"
            repo, revision = (
                ENGLISH_RELEASES[size] if language == "en" else EDITION_MODELS[name]
            )
            parents[name] = {"repo": repo, "revision": revision}
    return LabSource(
        repo=MULTILINGUAL_LAB_REPO,
        revision=MULTILINGUAL_LAB_REVISION,
        sha256=MULTILINGUAL_LAB_SHA256,
        dataset=MULTILINGUAL_DATASET,
        parents=parents,
    )


RELEASES.update(
    {
        f"usem-{size}-multilingual": Release(
            f"multilingual-{size}-d64-int8-row",
            "",
            EDITION_LOSSES[size],
            MULTILINGUAL_CEILINGS[size],
            _multilingual_source(),
        )
        for size in SIZES
    }
)


def official_name(repository: str) -> str:
    """The name used in prose, titles and tables for a repository name.

    `usem-500k-en` is `µSEM-500K-en`. The sign is U+00B5, as in the docs.
    """
    parts = repository.split("-")
    if len(parts) != 3 or parts[0] != "usem":
        raise ValueError(f"{repository!r} is not a usem-<size>-<language> name")
    _, size, language = parts
    if size not in SIZES or language not in LANGUAGES:
        raise ValueError(
            f"{repository!r} has a size or language outside the convention"
        )
    return f"µSEM-{size.upper()}-{language}"


def _release(repository: str) -> Release:
    official_name(repository)
    if repository not in RELEASES:
        raise ModelError(f"{repository} is not a release this tool knows")
    return RELEASES[repository]


def _check_sums(folder: Path, expected: Mapping[str, str]) -> None:
    for name in MODEL_FILES:
        path = folder / name
        if not path.is_file():
            raise ModelError(f"{path} is missing")
        if sha256_file(path) != expected[name]:
            raise ModelError(f"{path} does not match its checksum")


def build_release(repository: str, lab: Path, out: Path) -> dict:
    """Copies the pinned Lab folder of a release to `out` and writes its manifest."""
    release = _release(repository)
    source = lab / release.lab_folder
    _check_sums(source, release.lab.sha256[release.lab_folder])
    stored, image = check_image(source)
    if len(image) > release.max_packed_bytes:
        raise ModelError(
            f"{source / 'packed.bin'} is {len(image)} bytes, over the "
            f"{release.max_packed_bytes} byte ceiling"
        )
    out.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(source / name, out / name)
    sums = "".join(
        f"{sha256_file(out / name)}  {name}\n" for name in sorted(MODEL_FILES)
    )
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    rows, width = stored.data.shape
    manifest = {
        "name": official_name(repository),
        "repository": repository,
        "vocab_size": rows,
        "dim": width,
        "parameters": rows * width,
        "encoding": stored.encoding,
        "breakdown": breakdown(image),
        "sources": {
            "model": {
                "repo": release.lab.repo,
                "revision": release.lab.revision,
                "folder": release.lab_folder,
            },
            **{name: dict(parent) for name, parent in release.lab.parents.items()},
            "split": {
                "repo": release.lab.dataset[0],
                "revision": release.lab.dataset[1],
            },
            "packer": {"repo": PACKER_REPO, "revision": PACKER_REVISION},
        },
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def _listed_sums(folder: Path) -> dict[str, str]:
    path = folder / "SHA256SUMS"
    if not path.is_file():
        raise ModelError(f"{path} is missing")
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        sums[name] = digest
    for name in MODEL_FILES:
        if name not in sums:
            raise ModelError(f"{path} does not list {name}")
    return sums


def _check_manifest(folder: Path, shape: tuple[int, ...], packed_bytes: int) -> None:
    """`manifest.json` is what a catalog reads, so it must exist and match the image."""
    path = folder / "manifest.json"
    if not path.is_file():
        raise ModelError(f"{path} is missing")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    found = (manifest.get("vocab_size"), manifest.get("dim"))
    if (
        found != tuple(shape)
        or manifest.get("breakdown", {}).get("total") != packed_bytes
    ):
        raise ModelError(f"{path} does not describe the image of this folder")


def check_release(folder: Path) -> float:
    """Checks a release folder as firmware would receive it.

    Every file must match `SHA256SUMS`, `packed.bin` must decode to the rows of the
    folder, `manifest.json` must describe that image, and the host must reproduce every vector of `reference.json`. Returns the
    largest difference of a vector component.
    """
    _check_sums(folder, _listed_sums(folder))
    _, image = check_image(folder)
    model = load_model(folder)
    _check_manifest(folder, model.table.shape, len(image))
    path = folder / "reference.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["texts"]
    texts = [entry["text"] for entry in entries]
    vectors = embed(model, texts)
    largest = 0.0
    for entry, vector in zip(entries, vectors, strict=True):
        if entry["ids_with_unk"] != encode_ids(model, entry["text"], keep_unk=True):
            raise ModelError(f"{path} has other token ids for {entry['text'][:40]!r}")
        largest = max(
            largest, float(np.abs(vector - np.array(entry["vector"], np.float32)).max())
        )
    if largest > TOLERANCE:
        raise ModelError(f"{path} differs by {largest:.3g}, over {TOLERANCE}")
    return largest


def _bare(scores: Mapping) -> dict:
    """Scores without their per-case outcomes and without a judgment of the Lab.

    Nested mappings, such as the scores of each language, are cleaned too.
    """
    return {
        k: _bare(v) if isinstance(v, Mapping) else v
        for k, v in scores.items()
        if k not in ("outcomes", "against_reference")
    }


def evidence(repository: str, potion: Mapping, shapes: Mapping) -> dict:
    """The scores of a release on one split, against Potion and C3, as recorded.

    `potion` holds the scores of the #88 Lab and `shapes` those of the #87 Lab, on the
    same split. Both limits are judged with the loss limit of the release.
    """
    release = _release(repository)
    results = shapes["results"]
    candidate = results[release.lab_folder]
    control = results[release.control]
    reference = results["reference"]
    base = potion[POTION_CONTROL]
    for scores in (base, reference, control):
        for name in METRICS:
            if set(scores["outcomes"][name]) != set(candidate["outcomes"][name]):
                raise ValueError(f"the {name} scores are not of the same cases")

    def judged(against: dict) -> dict:
        return compare(candidate, against) | {
            "shortfalls": shortfalls(candidate, against, release.max_loss)
        }

    return {
        "split": shapes["split"],
        "candidate": _bare(candidate),
        "potion": _bare(base),
        "reference": _bare(reference),
        "size_matched_control": {"folder": release.control, "scores": _bare(control)},
        "against_potion": judged(base),
        "against_reference": judged(reference),
    }


def edition_evidence(repository: str, scores: Mapping) -> dict:
    """The recorded scores of a language edition on one split, without per-case outcomes.

    `scores` is the output of `edition-score`. It keeps the comparisons with both
    Potion references and with the English release, and the limits that are missed.
    """
    official_name(repository)
    _, size, language = repository.split("-")
    entry = scores["sizes"].get(size) if scores.get("language") == language else None
    if entry is None:
        raise ValueError(f"the scores hold no entry for {repository}")
    kept = {
        name: _bare(value) if isinstance(value, Mapping) else value
        for name, value in entry.items()
    }
    return {"split": scores["split"]} | kept
