"""Retraining of the 4,000 entry vocabulary (veeso/esp-agent#117)."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from datasets import Dataset

from usem_embedded.compact import check_reference
from usem_embedded.coverage import case_subsets, subset_scores
from usem_embedded.distill import distill_rows
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.evaluate import Cases, compare, measure, objective, shortfalls
from usem_embedded.export import export_model, write_json
from usem_embedded.pins import (
    SPLIT_REVISION,
    TEACHER_REPO,
    TEACHER_REVISION,
    VOCAB_LAB_REPO,
    VOCAB_LAB_REVISION,
    VOCAB_LAB_SHA256,
)
from usem_embedded.quantize import Encoding, decode
from usem_embedded.quantize import encode as quantize
from usem_embedded.sizes import write_manifest
from usem_embedded.train import (
    NegativeMode,
    Recipe,
    fine_tune,
    training_data,
)
from usem_embedded.vocab import SPECIALS, VocabPlan, read_plan

# Shape name -> (source folder of the vocabulary Lab model, width).
SHAPES: dict[str, tuple[str, int]] = {
    "v4k-d128": ("v4k-f32", 128),
    "v8k-d64": ("v8k-f32", 64),
    "v4k-d64": ("v4k-f32", 64),
}
# The two shapes that choose the recipe and make the decision.
DECIDING = ("v4k-d128", "v8k-d64")
# The spec's loss limit against C3, per shape: 500K shapes 3 points, 250K 5 points.
MAX_LOSS = {"v4k-d128": 0.03, "v8k-d64": 0.03, "v4k-d64": 0.05}


def check_inputs(
    vocab_lab: Path,
    pins: Mapping[str, Mapping[str, str]] = VOCAB_LAB_SHA256,
) -> None:
    """Refuses an input folder whose files differ from the pinned revision."""
    for folder, files in pins.items():
        for name, expected in files.items():
            if sha256_file(vocab_lab / folder / name) != expected:
                raise ModelError(f"checksum mismatch for {folder}/{name}")


def teacher_block(
    rows: np.ndarray,
    plan: VocabPlan,
    dim: int,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """`dim` teacher columns, scaled to the mean non-special row norm of `rows`.

    Returns the float32 block and the scale applied to it. The rows of the special
    tokens are zero.
    """
    added = distill_rows(plan, TEACHER_REPO, TEACHER_REVISION, dim=dim, encode=encode)
    added[: len(SPECIALS)] = 0
    body = slice(len(SPECIALS), None)
    scale = float(
        np.linalg.norm(rows[body], axis=1).mean()
        / np.linalg.norm(added[body], axis=1).mean()
    )
    return (added * scale).astype(np.float32), scale


def widen_rows(
    rows: np.ndarray,
    plan: VocabPlan,
    width: int,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Appends teacher columns to `rows`, scaled to the norm of the copied block.

    Returns the wider rows and the scale applied to the added block. The added
    columns of the special tokens are zero.
    """
    if width <= rows.shape[1]:
        raise ValueError(f"width must be wider than {rows.shape[1]}, not {width}")
    block, scale = teacher_block(rows, plan, width - rows.shape[1], encode)
    return np.concatenate([rows, block], axis=1).astype(np.float32), scale


def start_rows(
    vocab_lab: Path,
    shape: str,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """The rows a shape starts training from, with the `init` record of `recipe.json`."""
    source, width = SHAPES[shape]
    model = load_model(vocab_lab / source)
    rows = model.table
    init: dict = {
        "source": source,
        "vocab_revision": VOCAB_LAB_REVISION,
        "width": width,
    }
    if width != rows.shape[1]:
        plan = read_plan(vocab_lab / source / "plan.json")
        added = width - rows.shape[1]
        rows, scale = widen_rows(rows, plan, width, encode)
        init |= {
            "added_columns": added,
            "scale": scale,
            "teacher_repo": TEACHER_REPO,
            "teacher_revision": TEACHER_REVISION,
        }
    return rows, init | {"sha256": hashlib.sha256(rows.tobytes()).hexdigest()}


ENCODINGS: tuple[Encoding, ...] = ("f32", "int8-row")
LEARNING_RATES = (0.05, 0.2, 1.0)
EPOCHS = (1, 3)
SELECTABLE: tuple[NegativeMode, ...] = ("triplet", "margin")
# The "none" recipes run first as a logged reference, then the 12 selectable ones.
GRID: list[Recipe] = [
    Recipe(lr=lr, epochs=epochs, negatives=negatives)
    for negatives in ("none", *SELECTABLE)
    for lr in LEARNING_RATES
    for epochs in EPOCHS
]
# "Clearly beats" on validation: Hit@3 at least 1 point above, routing at most 1 below.
BEAT_HIT_POINTS = 0.01
BEAT_ROUTING_SLACK = 0.01
TOLERANCE = 1e-9
CHOICE_RULE = (
    "On validation with INT8 per row, over the 12 selectable recipes: a recipe "
    "qualifies when v4k-d128 and v8k-d64 each make at most as many wrong actions "
    "as C3. Among qualifying recipes, the highest mean objective of the two shapes. "
    "If none qualifies, the lowest worst-case wrong actions, then the highest mean "
    "objective. Ties go to the lower learning rate, then fewer epochs, then triplet "
    "before margin."
)
SUMMARY_KEYS = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")


def _summary(result: Mapping, control: Mapping, shape: str) -> dict:
    return (
        {key: result[key] for key in SUMMARY_KEYS}
        | {"objective": objective(result)}
        | {"shortfalls": shortfalls(result, control, MAX_LOSS[shape])}
    )


def score_run(
    shape: str,
    recipe: Recipe | None,
    rows: np.ndarray,
    tokenizer_json: Path,
    cases: Cases,
    control: Mapping,
    out: Path,
) -> dict:
    """Scores rows as F32 and as decoded INT8 per row, through exported folders.

    Rows that are not finite cannot be quantized: the run is recorded as failed.
    """
    entry: dict = {"shape": shape, "recipe": asdict(recipe) if recipe else None}
    if not np.isfinite(rows).all():
        return entry | {"failed": "non-finite rows"}
    for encoding in ENCODINGS:
        stored = rows if encoding == "f32" else decode(quantize(rows, encoding))
        folder = out / encoding
        export_model(tokenizer_json, stored, {}, folder, texts=())
        entry[encoding] = _summary(measure(load_model(folder), cases), control, shape)
    return entry


def clearly_beats(candidate: Mapping, control: Mapping) -> bool:
    """No more wrong actions, routing at most 1 point below, Hit@3 at least 1 above."""
    return bool(
        candidate["wrong_actions"] <= control["wrong_actions"]
        and candidate["routing_accuracy"]
        >= control["routing_accuracy"] - BEAT_ROUTING_SLACK - TOLERANCE
        and candidate["hit_at_3"] >= control["hit_at_3"] + BEAT_HIT_POINTS - TOLERANCE
    )


def choose_recipe(runs: Sequence[dict], control: Mapping) -> Recipe:
    """The recipe chosen on validation by `CHOICE_RULE`. The "none" mode never wins."""
    groups: dict[tuple, dict[str, dict]] = {}
    for run in runs:
        recipe = run.get("recipe")
        if recipe is None or recipe["negatives"] == "none":
            continue
        key = (recipe["negatives"], recipe["lr"], recipe["epochs"])
        groups.setdefault(key, {})[run["shape"]] = run
    candidates = []
    for (negatives, lr, epochs), by_shape in groups.items():
        if any(
            by_shape.get(shape, {"failed": True}).get("failed") for shape in DECIDING
        ):
            continue
        scored = [by_shape[shape]["int8-row"] for shape in DECIDING]
        wrong = [score["wrong_actions"] for score in scored]
        mean = round(sum(score["objective"] for score in scored) / len(scored), 12)
        order = (lr, epochs, SELECTABLE.index(negatives))
        qualifies = all(w <= control["wrong_actions"] for w in wrong)
        key = (0, -mean, *order) if qualifies else (1, max(wrong), -mean, *order)
        candidates.append((key, Recipe(lr=lr, epochs=epochs, negatives=negatives)))
    if not candidates:
        raise ValueError("no selectable recipe has a finished run for both shapes")
    return min(candidates, key=lambda candidate: candidate[0])[1]


def export_shape(
    shape: str,
    rows: np.ndarray,
    recipe: Recipe,
    init: dict,
    vocab_lab: Path,
    out: Path,
) -> dict:
    """Writes `<shape>-f32` and `<shape>-int8-row`, with the plan of the source folder."""
    source = vocab_lab / SHAPES[shape][0]
    summary = {}
    for encoding in ENCODINGS:
        stored = rows if encoding == "f32" else decode(quantize(rows, encoding))
        name = f"{shape}-{encoding}"
        record = {
            "shape": shape,
            "encoding": encoding,
            "recipe": asdict(recipe),
            "init": init,
            "vocab_lab_revision": VOCAB_LAB_REVISION,
            "split_revision": SPLIT_REVISION,
        }
        files = export_model(source / "tokenizer.json", stored, record, out / name)
        shutil.copyfile(source / "plan.json", out / name / "plan.json")
        summary[name] = files | {"plan.json": sha256_file(out / name / "plan.json")}
    return summary


def git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sweep(
    reference_dir: Path,
    vocab_lab: Path,
    dataset: Path,
    out: Path,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> dict:
    """Scores the start rows and every grid recipe on validation, then exports.

    Every shape is exported trained with the recipe chosen over the selectable ones.
    """
    check_reference(reference_dir)
    check_inputs(vocab_lab)
    out.mkdir(parents=True, exist_ok=True)
    cases = Cases(dataset, "validation")
    control = measure(load_model(reference_dir), cases)
    log = out / "runs.jsonl"
    log.unlink(missing_ok=True)

    def record(entry: dict) -> None:
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, sort_keys=True) + "\n")
        print(json.dumps(entry, sort_keys=True), flush=True)

    starts = {shape: start_rows(vocab_lab, shape, encode) for shape in SHAPES}
    tokenizers = {
        shape: vocab_lab / SHAPES[shape][0] / "tokenizer.json" for shape in SHAPES
    }
    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for shape, (rows, _) in starts.items():
            entry = score_run(
                shape,
                None,
                rows,
                tokenizers[shape],
                cases,
                control,
                Path(scratch) / "start",
            )
            record(entry)
        data: dict[NegativeMode, Dataset | dict[str, Dataset]] = {}
        trained: dict[tuple, np.ndarray] = {}
        for recipe in GRID:
            if recipe.negatives not in data:
                data[recipe.negatives] = training_data(dataset, recipe)
            for shape, (rows, _) in starts.items():
                result = fine_tune(
                    tokenizers[shape],
                    rows,
                    data[recipe.negatives],
                    recipe,
                    Path(scratch) / "train",
                )
                trained[shape, recipe] = result
                entry = score_run(
                    shape,
                    recipe,
                    result,
                    tokenizers[shape],
                    cases,
                    control,
                    Path(scratch) / "run",
                )
                runs.append(entry)
                record(entry)
    chosen = choose_recipe(runs, control)
    selection = {
        "recipe": asdict(chosen),
        "rule": CHOICE_RULE,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "control": {key: control[key] for key in SUMMARY_KEYS},
    }
    write_json(out / "selection.json", selection)
    for shape, (_, init) in starts.items():
        export_shape(shape, trained[shape, chosen], chosen, init, vocab_lab, out)
    return selection


def score_retrain(reference_dir: Path, lab: Path, dataset: Path, split: str) -> dict:
    """Scores the reference and every folder of `lab` on one split.

    Each folder is judged against the reference by the loss limit of its shape.
    Beside it, the deciding shapes are compared with each other at each encoding.
    """
    cases = Cases(dataset, split)
    reference = load_model(reference_dir)
    control = measure(reference, cases)
    subsets = case_subsets(
        dataset, split, dataset / "authored" / "families.yaml", reference
    )
    results: dict[str, dict] = {"reference": control}
    for folder in sorted(p for p in lab.iterdir() if (p / "recipe.json").exists()):
        recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        shape, encoding = recipe["shape"], recipe["encoding"]
        result = measure(load_model(folder), cases)
        results[folder.name] = result | {
            "shape": shape,
            "encoding": encoding,
            "against_reference": compare(result, control)
            | {"shortfalls": shortfalls(result, control, MAX_LOSS[shape])},
        }
    four, eight = DECIDING
    scores: dict = {
        "split": split,
        "results": results,
        "subsets": {name: subset_scores(r, subsets) for name, r in results.items()},
        "against_control": {
            encoding: compare(
                results[f"{four}-{encoding}"], results[f"{eight}-{encoding}"]
            )
            for encoding in ENCODINGS
            if f"{four}-{encoding}" in results and f"{eight}-{encoding}" in results
        },
        "precision": {
            result["shape"]: compare(result, results[f"{result['shape']}-f32"])
            for name, result in results.items()
            if name != "reference" and result["encoding"] == "int8-row"
        },
    }
    if split == "validation":
        scores["validation_verdict"] = _first_rules(scores)
    return scores


def _first_rules(scores: Mapping) -> dict:
    """Rules 1 and 2 of the stop rule: the limits, then clearly beating 8,000 × 64."""
    four, eight = (scores["results"][f"{shape}-int8-row"] for shape in DECIDING)
    missed = list(four["against_reference"]["shortfalls"])
    beats = clearly_beats(four, eight)
    return {
        "shortfalls": missed,
        "clearly_beats": beats,
        "passes": not missed and beats,
    }


def decide(validation: Mapping, test: Mapping) -> dict:
    """Applies the stop rule. The first rule that fails is the measured blocker."""
    rules = _first_rules(validation)
    test_missed = list(
        test["results"]["v4k-d128-int8-row"]["against_reference"]["shortfalls"]
    )
    blocker = None
    if rules["shortfalls"]:
        blocker = f"validation limits: {', '.join(rules['shortfalls'])}"
    elif not rules["clearly_beats"]:
        blocker = "does not clearly beat trained 8,000 × 64"
    elif test_missed:
        blocker = f"test limits: {', '.join(test_missed)}"
    return {
        "verdict": "drop" if blocker else "keep",
        "blocker": blocker,
        "validation": rules,
        "test": {"shortfalls": test_missed},
    }


def write_retrain_manifest(lab: Path) -> dict:
    """The #86 manifest of the packed images, plus the inputs of this experiment."""
    manifest = write_manifest(lab)
    manifest["vocab_lab"] = {"repo": VOCAB_LAB_REPO, "revision": VOCAB_LAB_REVISION}
    manifest["teacher"] = {"repo": TEACHER_REPO, "revision": TEACHER_REVISION}
    write_json(lab / "manifest.json", manifest)
    return manifest
