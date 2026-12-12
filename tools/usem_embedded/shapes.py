"""Compact shapes of the 500K and 1M budgets (veeso/esp-agent#87)."""

import copy
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from usem_embedded.coverage import case_subsets, subset_scores
from usem_embedded.embed import load_model
from usem_embedded.evaluate import Cases, compare, measure, shortfalls
from usem_embedded.export import export_model
from usem_embedded.pins import (
    SPLIT_REVISION,
    TEACHER_REPO,
    TEACHER_REVISION,
    VOCAB_LAB_REVISION,
)
from usem_embedded.quantize import decode
from usem_embedded.quantize import encode as quantize
from usem_embedded.reduce import reduce_rows
from usem_embedded.retrain import ENCODINGS, teacher_block, widen_rows
from usem_embedded.train import Recipe, fine_tune, training_data
from usem_embedded.vocab import read_plan


@dataclass(frozen=True)
class Shape:
    """A family shape: the vocabulary folder it takes rows from, width and budget."""

    source: str
    width: int
    budget: str


SHAPES = {
    "v16k-d32": Shape("v16k-f32", 32, "500k"),
    "v8k-d64": Shape("v8k-f32", 64, "500k"),
    "v16k-d64": Shape("v16k-f32", 64, "1m"),
    "v8k-d128": Shape("v8k-f32", 128, "1m"),
}
# Start name -> shape. A start is how the rows of a shape begin before training.
STARTS = {
    "v16k-d32-pca": "v16k-d32",
    "v16k-d32-teacher": "v16k-d32",
    "v8k-d64-copied": "v8k-d64",
    "v16k-d64-copied": "v16k-d64",
    "v8k-d128-widened": "v8k-d128",
}


def start_rows(
    vocab_lab: Path,
    start: str,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """The rows a start trains from, with the `init` record of `recipe.json`."""
    shape = SHAPES[STARTS[start]]
    model = load_model(vocab_lab / shape.source)
    rows = model.table
    init: dict = {
        "source": shape.source,
        "start": start,
        "vocab_revision": VOCAB_LAB_REVISION,
        "width": shape.width,
    }
    kind = start.rsplit("-", 1)[1]
    if kind == "pca":
        rows = reduce_rows(rows, shape.width)
    elif kind in ("teacher", "widened"):
        plan = read_plan(vocab_lab / shape.source / "plan.json")
        if kind == "teacher":
            rows, scale = teacher_block(rows, plan, shape.width, encode)
        else:
            rows, scale = widen_rows(rows, plan, shape.width, encode)
        init |= {
            "scale": scale,
            "teacher_repo": TEACHER_REPO,
            "teacher_revision": TEACHER_REVISION,
        }
    return rows, init | {"sha256": hashlib.sha256(rows.tobytes()).hexdigest()}


# The recipe of #117, fixed for every shape: there is no grid here.
RECIPE = Recipe(lr=0.2, epochs=3, negatives="triplet")
# The spec's loss limit against C3, per budget: 500K 3 points, 1M 2 points.
MAX_LOSS = {"500k": 0.03, "1m": 0.02}
TREATMENTS = ("start", "trained")
CANDIDATES = tuple(
    f"{start}-{treatment}" for treatment in TREATMENTS for start in STARTS
)
# (effect, a, b) over starts: what changes from `b` to `a` at one treatment.
EFFECTS = (
    ("width", "v16k-d32-pca", "v16k-d64-copied"),
    ("width", "v16k-d32-teacher", "v16k-d64-copied"),
    ("width", "v8k-d128-widened", "v8k-d64-copied"),
    ("vocabulary", "v8k-d64-copied", "v16k-d64-copied"),
    ("shape", "v16k-d32-pca", "v8k-d64-copied"),
    ("shape", "v16k-d32-teacher", "v8k-d64-copied"),
    ("shape", "v8k-d128-widened", "v16k-d64-copied"),
)


def build_candidates(
    vocab_lab: Path,
    dataset: Path,
    out: Path,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> None:
    """Writes every candidate as `<candidate>-f32` and `<candidate>-int8-row`.

    Each start is exported as it is and trained once with `RECIPE`. The plan and
    tokenizer of a folder are those of the vocabulary its rows come from.
    """
    data = training_data(dataset, RECIPE)
    with tempfile.TemporaryDirectory() as scratch:
        for start, shape_name in STARTS.items():
            shape = SHAPES[shape_name]
            source = vocab_lab / shape.source
            rows, init = start_rows(vocab_lab, start, encode)
            trained = fine_tune(
                source / "tokenizer.json", rows, data, RECIPE, Path(scratch)
            )
            for treatment, stored_rows in zip(TREATMENTS, (rows, trained), strict=True):
                for encoding in ENCODINGS:
                    stored = (
                        stored_rows
                        if encoding == "f32"
                        else decode(quantize(stored_rows, encoding))
                    )
                    name = f"{start}-{treatment}"
                    record = {
                        "candidate": name,
                        "start": start,
                        "shape": shape_name,
                        "budget": shape.budget,
                        "treatment": treatment,
                        "encoding": encoding,
                        "recipe": asdict(RECIPE) if treatment == "trained" else None,
                        "init": init,
                        "vocab_lab_revision": VOCAB_LAB_REVISION,
                        "split_revision": SPLIT_REVISION,
                    }
                    folder = out / f"{name}-{encoding}"
                    export_model(source / "tokenizer.json", stored, record, folder)
                    shutil.copyfile(source / "plan.json", folder / "plan.json")


def _without_shortfalls(comparison: dict) -> dict:
    """A comparison between two candidates: no limit applies to it."""
    return {key: value for key, value in comparison.items() if key != "shortfalls"}


def score_shapes(reference_dir: Path, lab: Path, dataset: Path, split: str) -> dict:
    """Scores the reference and every folder of `lab` on one split.

    Each folder is judged against the reference by the loss limit of its budget.
    INT8 per row is compared with F32 (precision), trained rows with their start
    (training), and the `EFFECTS` are compared at INT8 per row, for each treatment.
    """
    cases = Cases(dataset, split)
    reference = load_model(reference_dir)
    control = measure(reference, cases)
    subsets = case_subsets(
        dataset, split, dataset / "authored" / "families.yaml", reference
    )
    results: dict[str, dict] = {"reference": control}
    for folder in sorted(p for p in lab.iterdir() if (p / "recipe.json").exists()):
        record = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        entry = measure(load_model(folder), cases) | {
            key: record[key]
            for key in ("candidate", "shape", "budget", "treatment", "encoding")
        }
        entry["against_reference"] = compare(entry, control) | {
            "shortfalls": shortfalls(entry, control, MAX_LOSS[entry["budget"]])
        }
        results[folder.name] = entry

    def int8(candidate: str) -> dict:
        return results[f"{candidate}-int8-row"]

    return {
        "split": split,
        "results": results,
        "subsets": {name: subset_scores(r, subsets) for name, r in results.items()},
        "precision": {
            name: _without_shortfalls(compare(int8(name), results[f"{name}-f32"]))
            for name in CANDIDATES
        },
        "training": {
            start: _without_shortfalls(
                compare(int8(f"{start}-trained"), int8(f"{start}-start"))
            )
            for start in STARTS
        },
        "effects": [
            _without_shortfalls(compare(int8(f"{a}-{t}"), int8(f"{b}-{t}")))
            | {
                "effect": effect,
                "treatment": t,
                "a": f"{a}-{t}",
                "b": f"{b}-{t}",
                "wrong_actions": [int8(f"{n}-{t}")["wrong_actions"] for n in (a, b)],
            }
            for t in TREATMENTS
            for effect, a, b in EFFECTS
        ],
    }


REFERENCE_VARIANT = "usem-d64-f32"
# The board limits against the first `usem-d64-f32` run of the session.
BOARD_RATIO = 1.25
BOARD_BYTES = 1024
REPRESENTATIVE_RULE = (
    "On validation, INT8 per row: among the candidates of a shape without a "
    "shortfall, the highest Hit@3, then fewer wrong actions, then CANDIDATES order. "
    "If none is without a shortfall: fewest shortfalls, then fewer wrong actions, "
    "then the highest Hit@3, then CANDIDATES order."
)
BUDGET_RULE = (
    "Among the representatives of a budget with no validation shortfall and no board "
    "miss: the highest validation Hit@3, then fewer packed bytes, then lower warm "
    "search latency. If none qualifies, the budget is a blocker that names the "
    "closest shape: fewest misses in total, then the highest Hit@3."
)


def _shape_of(candidate: str) -> str:
    return STARTS[candidate.rsplit("-", 1)[0]]


def representatives(validation: Mapping) -> dict[str, dict]:
    """The candidate that stands for each shape on the board, by `REPRESENTATIVE_RULE`."""
    chosen = {}
    for shape in SHAPES:
        scored = [
            (order, validation["results"][f"{name}-int8-row"])
            for order, name in enumerate(CANDIDATES)
            if _shape_of(name) == shape
        ]

        def key(item: tuple[int, Mapping]) -> tuple:
            order, run = item
            missed = run["against_reference"]["shortfalls"]
            if not missed:
                return (0, -run["hit_at_3"], run["wrong_actions"], order)
            return (1, len(missed), run["wrong_actions"], -run["hit_at_3"], order)

        _, best = min(scored, key=key)
        chosen[shape] = {
            "candidate": best["candidate"],
            "shortfalls": list(best["against_reference"]["shortfalls"]),
            "routing_accuracy": best["routing_accuracy"],
            "wrong_actions": best["wrong_actions"],
            "hit_at_3": best["hit_at_3"],
        }
    return chosen


def judge_board(runs: Sequence[Mapping]) -> list[dict]:
    """Each board run with the limits it misses against the first reference run."""
    if not runs or runs[0]["variant"] != REFERENCE_VARIANT:
        raise ValueError(f"the first board run must be {REFERENCE_VARIANT}")
    base = runs[0]
    judged = []
    for run in runs:
        missed = []
        for name, key in (
            ("warm_search", "search_warm_us"),
            ("warm_turn", "turn_warm_us"),
        ):
            if run[key] > BOARD_RATIO * base[key]:
                missed.append(name)
        for name, key in (("peak_heap", "peak_heap"), ("stack", "stack_used")):
            if run[key] > base[key] + BOARD_BYTES:
                missed.append(name)
        if run["search_allocations_warmed"] != 0:
            missed.append("allocations")
        judged.append(dict(run) | {"missed": missed})
    return judged


def select_shapes(
    validation: Mapping, runs: Sequence[Mapping], sizes: Mapping[str, int]
) -> dict:
    """The shape of each budget, by `BUDGET_RULE`. `sizes` maps folder to packed bytes.

    Refuses a board run that did not measure the representative of its shape.
    """
    chosen = representatives(validation)
    judged = {run["variant"]: run for run in judge_board(runs)}
    missed: dict[str, list[str]] = {}
    for shape, representative in chosen.items():
        run = judged.get(f"usem-{shape}-int8-row")
        if run is None or run["candidate"] != representative["candidate"]:
            raise ValueError(
                f"the board run of {shape} is not the representative "
                f"{representative['candidate']}"
            )
        missed[shape] = representative["shortfalls"] + run["missed"]
    budgets = {}
    for budget in ("500k", "1m"):
        names = [shape for shape, s in SHAPES.items() if s.budget == budget]
        qualifying = [shape for shape in names if not missed[shape]]
        if qualifying:
            verdict, shape = (
                "recommend",
                min(
                    qualifying,
                    key=lambda n: (
                        -chosen[n]["hit_at_3"],
                        sizes[f"{chosen[n]['candidate']}-int8-row"],
                        judged[f"usem-{n}-int8-row"]["search_warm_us"],
                    ),
                ),
            )
        else:
            verdict, shape = (
                "blocker",
                min(names, key=lambda n: (len(missed[n]), -chosen[n]["hit_at_3"])),
            )
        (other,) = (n for n in names if n != shape)
        budgets[budget] = {
            "verdict": verdict,
            "shape": shape,
            "candidate": chosen[shape]["candidate"],
            "control": chosen[other]["candidate"],
            "missed": {n: missed[n] for n in names},
        }
    return {"representatives": chosen, "budgets": budgets}


def confirm(selection: Mapping, test: Mapping) -> dict:
    """The selection with the test shortfalls of each choice and of its control.

    A test miss does not undo the choice: it is an open release question.
    """
    confirmed = copy.deepcopy(dict(selection))
    for budget in confirmed["budgets"].values():
        for key, candidate in (
            ("test_shortfalls", budget["candidate"]),
            ("control_test_shortfalls", budget["control"]),
        ):
            result = test["results"][f"{candidate}-int8-row"]
            budget[key] = list(result["against_reference"]["shortfalls"])
    return confirmed
