"""Build and verify `usem-corpus-multilingual`, the six language datasets in one.

The dataset keeps one folder per language, `<language>/data/*.jsonl`, so every
reader of a single-language dataset works on each folder unchanged.
"""

import hashlib
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

from usem_embedded.editions import check_datasets
from usem_embedded.embed import ModelError, sha256_file
from usem_embedded.export import BASELINE_TEXTS, write_json
from usem_embedded.pins import (
    CORPUS_EN_LICENSE_SHA256,
    CORPUS_MULTILINGUAL_MANIFEST_SHA256,
    EDITION_DATASETS,
    SPLIT_REPO,
    SPLIT_REVISION,
)
from usem_embedded.split import _write_records, normalized, read_records

__all__ = [
    "LANGUAGES",
    "build_multilingual",
    "check_multilingual",
    "sha256_file",
]

LANGUAGES = ("en", "it", "fr", "de", "zh", "es")
# Tables whose records carry an id that a translation shares with its original.
TRANSLATED = ("commands", "passages", "queries", "general")
# Tables that must never train on a text another language holds out.
LEAKING = ("passages", "queries")
SHOWN = 5


def _source(code: str) -> dict:
    repo, revision = (
        (SPLIT_REPO, SPLIT_REVISION) if code == "en" else EDITION_DATASETS[code]
    )
    return {"repo": repo, "revision": revision}


def _same_split(tables: Mapping[str, Mapping[str, list[dict]]]) -> None:
    """Refuses an id that is in `train` for one language and held out for another."""
    for name in TRANSLATED:
        splits: dict[str, dict[str, str]] = {}
        for code, records in tables.items():
            for record in records.get(name, ()):
                splits.setdefault(record["id"], {})[code] = record["split"]
        moved = [
            f"{name} {record_id!r}: {found}"
            for record_id, found in sorted(splits.items())
            if len(set(found.values())) > 1
        ]
        if moved:
            raise ModelError(
                f"{len(moved)} translations are in another split, such as "
                + "; ".join(moved[:SHOWN])
            )


def _held_out(
    tables: Mapping[str, Mapping[str, list[dict]]], name: str
) -> dict[str, set[str]]:
    """The normalized held-out texts of table `name` by language."""
    return {
        code: {
            normalized(record["text"])
            for record in records.get(name, ())
            if record["split"] != "train"
        }
        for code, records in tables.items()
    }


def _others(held: Mapping[str, set[str]], code: str) -> set[str]:
    return set().union(*(texts for other, texts in held.items() if other != code))


def _no_leaks(tables: Mapping[str, Mapping[str, list[dict]]]) -> None:
    """Refuses a training passage or query that another language holds out."""
    for name in LEAKING:
        held = _held_out(tables, name)
        for code, records in tables.items():
            elsewhere = _others(held, code)
            leaks = [
                f"{name} {record['id']!r} of {code}"
                for record in records.get(name, ())
                if record["split"] == "train"
                and normalized(record["text"]) in elsewhere
            ]
            if leaks:
                raise ModelError(
                    f"{len(leaks)} training texts leak a held-out text of another "
                    "language, such as " + "; ".join(leaks[:SHOWN])
                )


def _drop_held_out_commands(
    tables: dict[str, dict[str, list[dict]]],
) -> dict[str, int]:
    """Drops each training command that another language holds out."""
    held = _held_out(tables, "commands")
    dropped = {}
    for code, records in tables.items():
        elsewhere = _others(held, code)
        kept = [
            record
            for record in records["commands"]
            if record["split"] != "train" or normalized(record["text"]) not in elsewhere
        ]
        dropped[code] = len(records["commands"]) - len(kept)
        records["commands"] = kept
    return dropped


def _counts(records: Mapping[str, list[dict]]) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for name, table in records.items():
        for record in table:
            by_split = counts.setdefault(name, {})
            by_split[record["split"]] = by_split.get(record["split"], 0) + 1
    return counts


def build_multilingual(sources: Mapping[str, Path], out: Path) -> dict:
    """Writes the combined dataset to `out` and returns its manifest.

    Every check runs before anything is written. A translation in another split or
    a training passage or query that another language holds out stops the build
    with `ModelError`. A training command that another language holds out is
    dropped, and `manifest["dropped"]` counts them by language.
    """
    resolved_out = out.resolve()
    for folder in sources.values():
        if resolved_out.is_relative_to(folder.resolve()) or (
            out.is_dir() and folder.is_dir() and out.samefile(folder)
        ):
            raise ModelError(f"output {out} overlaps source dataset {folder}")

    for code in LANGUAGES:
        if code != "en":
            check_datasets(sources["en"], sources[code], code)
    licenses = {}
    for name, expected in CORPUS_EN_LICENSE_SHA256.items():
        path = sources["en"] / "LICENSES" / name
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ModelError(f"checksum mismatch for {path}")
        licenses[name] = contents

    manifests = {
        code: json.loads((sources[code] / "manifest.json").read_text(encoding="utf-8"))
        for code in LANGUAGES
    }
    data_paths = {
        code: [
            sources[code] / path
            for path in sorted(map(Path, manifests[code]["files"]))
            if path.parent == Path("data") and path.suffix == ".jsonl"
        ]
        for code in LANGUAGES
    }
    tables = {
        code: {path.stem: read_records(path) for path in paths}
        for code, paths in data_paths.items()
    }
    _same_split(tables)
    _no_leaks(tables)
    dropped = _drop_held_out_commands(tables)

    written = []
    for code in LANGUAGES:
        folder = out / code
        for path in data_paths[code]:
            target = folder / "data" / path.name
            if path.stem == "commands" and dropped[code]:
                _write_records(target, tables[code]["commands"])
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            written.append(target)
        lock = folder / "sources.lock.json"
        baseline = folder / "baseline.json"
        shutil.copyfile(sources[code] / "sources.lock.json", lock)
        if code == "en":
            baseline.write_text(
                json.dumps(list(BASELINE_TEXTS), ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
        else:
            shutil.copyfile(sources[code] / "baseline.json", baseline)
        written.extend((lock, baseline))
    (out / "LICENSES").mkdir(exist_ok=True)
    for name, contents in licenses.items():
        target = out / "LICENSES" / name
        target.write_bytes(contents)
        written.append(target)

    files = {
        path.relative_to(out).as_posix(): sha256_file(path) for path in sorted(written)
    }
    english = manifests["en"]
    manifest = {
        "language": "multilingual",
        "languages": list(LANGUAGES),
        "files": files,
        "source_datasets": {code: _source(code) for code in LANGUAGES},
        "counts": {code: _counts(tables[code]) for code in LANGUAGES},
        "dropped": dropped,
        "reviews": {
            code: manifests[code].get("review")
            if code != "en"
            else english.get("reviewed_on")
            for code in LANGUAGES
        },
        **{key: english[key] for key in ("salt", "scoring") if key in english},
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def check_multilingual(dataset: Path) -> None:
    """Raises `ModelError` unless `dataset` is the pinned combined dataset."""
    path = dataset / "manifest.json"
    if sha256_file(path) != CORPUS_MULTILINGUAL_MANIFEST_SHA256:
        raise ModelError(f"checksum mismatch for {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("language") != "multilingual":
        raise ModelError(f"{path} is not the multilingual dataset")
    for name, digest in manifest["files"].items():
        if sha256_file(dataset / name) != digest:
            raise ModelError(f"checksum mismatch for {dataset / name}")
