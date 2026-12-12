import hashlib
import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
from safetensors.numpy import save_file

from conftest import TINY_VOCAB, fake_teacher, plan_of, write_dataset
from usem_embedded import shapes
from usem_embedded.embed import load_model, sha256_file
from usem_embedded.quantize import decode, encode
from usem_embedded.reduce import reduce_rows
from usem_embedded.shapes import (
    CANDIDATES,
    EFFECTS,
    STARTS,
    build_candidates,
    confirm,
    judge_board,
    representatives,
    score_shapes,
    select_shapes,
    start_rows,
)
from usem_embedded.vocab import SPECIALS, write_plan

WIDTHS = {"v16k-d32": 2, "v8k-d64": 4, "v16k-d64": 4, "v8k-d128": 8}


@pytest.fixture
def vocab_lab(tiny_model, tmp_path, monkeypatch):
    """Both source folders, 4 wide, and the family shapes shrunk to match."""
    lab = tmp_path / "vocab"
    for source, shift in (("v16k-f32", 0), ("v8k-f32", 1)):
        shutil.copytree(tiny_model, lab / source)
        tokenizer = json.loads((lab / source / "tokenizer.json").read_text())
        tokenizer["truncation"] = {
            "direction": "Right",
            "max_length": 100 + shift,
            "strategy": "LongestFirst",
            "stride": 0,
        }
        (lab / source / "tokenizer.json").write_text(json.dumps(tokenizer))
        rows = load_model(tiny_model).table + shift
        save_file({"embeddings": rows}, lab / source / "model.safetensors")
        plan = replace(plan_of(TINY_VOCAB), stats={"source": source})
        write_plan(plan, lab / source / "plan.json")
    small = {n: replace(s, width=WIDTHS[n]) for n, s in shapes.SHAPES.items()}
    monkeypatch.setattr(shapes, "SHAPES", small)
    return lab


def body_norm(rows):
    return np.linalg.norm(rows[len(SPECIALS) :], axis=1).mean()


@pytest.mark.parametrize("start", list(STARTS))
def test_start_rows_at_each_width(vocab_lab, start):
    shape = shapes.SHAPES[STARTS[start]]
    source = load_model(vocab_lab / shape.source).table

    rows, init = start_rows(vocab_lab, start, encode=fake_teacher)

    assert rows.shape == (len(TINY_VOCAB), shape.width) and rows.dtype == np.float32
    assert init["source"] == shape.source and init["start"] == start
    assert init["sha256"] == hashlib.sha256(rows.tobytes()).hexdigest()
    if start.endswith("pca"):
        np.testing.assert_array_equal(rows, reduce_rows(source, shape.width))
    elif start.endswith("teacher"):
        np.testing.assert_array_equal(rows[: len(SPECIALS)], 0)
        np.testing.assert_allclose(body_norm(rows), body_norm(source), rtol=1e-5)
    else:
        np.testing.assert_array_equal(rows[:, : source.shape[1]], source)


@pytest.fixture
def lab(vocab_lab, tmp_path, monkeypatch):
    """Every candidate folder. Training is replaced by a visible change of the rows."""
    monkeypatch.setattr(shapes, "training_data", lambda dataset, recipe: None)
    monkeypatch.setattr(
        shapes, "fine_tune", lambda tokenizer, rows, data, recipe, out: rows * 2
    )
    out = tmp_path / "lab"
    build_candidates(vocab_lab, tmp_path / "data", out, encode=fake_teacher)
    return out


def test_build_candidates_exports_every_candidate(lab, vocab_lab):
    folders = {f"{c}-{e}" for c in CANDIDATES for e in ("f32", "int8-row")}
    assert {p.name for p in lab.iterdir()} == folders and len(folders) == 20
    for name in CANDIDATES:
        start, treatment = name.rsplit("-", 1)
        shape = shapes.SHAPES[STARTS[start]]
        rows, _ = start_rows(vocab_lab, start, encode=fake_teacher)
        expected = rows * 2 if treatment == "trained" else rows
        f32, int8 = lab / f"{name}-f32", lab / f"{name}-int8-row"
        np.testing.assert_array_equal(load_model(f32).table, expected)
        np.testing.assert_array_equal(
            load_model(int8).table, decode(encode(expected, "int8-row"))
        )
        for folder in (f32, int8):
            recipe = json.loads((folder / "recipe.json").read_text())
            assert (recipe["candidate"], recipe["shape"]) == (name, STARTS[start])
            assert (recipe["recipe"] is None) == (treatment == "start")
            for file in ("plan.json", "tokenizer.json"):
                source = vocab_lab / shape.source / file
                assert sha256_file(folder / file) == sha256_file(source)


def test_score_shapes_separates_the_effects(lab, tiny_model, tmp_path, monkeypatch):
    dataset = write_dataset(tmp_path / "scored")
    limits = {}
    real = shapes.shortfalls

    def spy(result, control, max_loss):
        limits[result["shape"]] = max_loss
        return real(result, control, max_loss)

    monkeypatch.setattr(shapes, "shortfalls", spy)

    scores = score_shapes(tiny_model, lab, dataset, "test")

    assert limits == {
        "v16k-d32": 0.03,
        "v8k-d64": 0.03,
        "v16k-d64": 0.02,
        "v8k-d128": 0.02,
    }
    assert set(scores["precision"]) == set(CANDIDATES)
    assert set(scores["training"]) == set(STARTS)
    assert len(scores["results"]) == 21 and "reference" in scores["results"]
    assert len(scores["effects"]) == 2 * len(EFFECTS)
    for effect in scores["effects"]:
        a, b = effect["a"], effect["b"]
        assert a.rsplit("-", 1)[1] == b.rsplit("-", 1)[1]  # same treatment
        of = [shapes.SHAPES[STARTS[n.rsplit("-", 1)[0]]] for n in (a, b)]
        if effect["effect"] == "width":
            assert of[0].source == of[1].source and of[0].width != of[1].width
        elif effect["effect"] == "vocabulary":
            assert of[0].source != of[1].source and of[0].width == of[1].width
        else:
            assert of[0].budget == of[1].budget
        assert "shortfalls" not in effect
        assert effect["wrong_actions"] == [
            scores["results"][f"{n}-int8-row"]["wrong_actions"] for n in (a, b)
        ]


def result(candidate, hit, wrong=10, missed=()):
    shape = STARTS[candidate.rsplit("-", 1)[0]]
    return {
        "candidate": candidate,
        "shape": shape,
        "encoding": "int8-row",
        "budget": shapes.SHAPES[shape].budget,
        "routing_accuracy": 0.19,
        "hit_at_3": hit,
        "wrong_actions": wrong,
        "against_reference": {"shortfalls": list(missed)},
    }


def validation(**changes):
    """Every candidate passes at Hit@3 0.60, except for the changes given."""
    results = {}
    for name in CANDIDATES:
        change = changes.get(name.replace("-", "_"), {"hit": 0.60})
        results[f"{name}-int8-row"] = result(name, **change)
    return {"split": "validation", "results": results}


@pytest.mark.parametrize(
    ("changes", "chosen"),
    [
        ({}, "v16k-d32-pca-start"),
        ({"v16k_d32_teacher_trained": {"hit": 0.61}}, "v16k-d32-teacher-trained"),
        (
            {"v16k_d32_pca_start": {"hit": 0.70, "missed": ["wrong_actions"]}},
            "v16k-d32-teacher-start",
        ),
        ({"v16k_d32_pca_trained": {"hit": 0.60, "wrong": 9}}, "v16k-d32-pca-trained"),
    ],
)
def test_representatives_follow_the_rule(changes, chosen):
    assert representatives(validation(**changes))["v16k-d32"]["candidate"] == chosen


def test_representative_of_a_failing_shape_misses_least():
    both = ["hit_at_3", "wrong_actions"]
    scores = validation(
        v8k_d64_copied_start={"hit": 0.62, "missed": both},
        v8k_d64_copied_trained={"hit": 0.50, "missed": ["hit_at_3"]},
    )
    chosen = representatives(scores)["v8k-d64"]
    assert chosen["candidate"] == "v8k-d64-copied-trained"
    assert chosen["shortfalls"] == ["hit_at_3"]


BASE = {
    "variant": "usem-d64-f32",
    "shape": None,
    "encoding": None,
    "candidate": None,
    "search_warm_us": 580,
    "turn_warm_us": 2960,
    "peak_heap": 4000,
    "stack_used": 4176,
    "search_allocations_warmed": 0,
}


@pytest.mark.parametrize(
    ("change", "missed"),
    [
        ({"search_warm_us": 725, "turn_warm_us": 3700}, []),
        ({"peak_heap": 5024, "stack_used": 5200}, []),
        ({"search_warm_us": 726}, ["warm_search"]),
        ({"turn_warm_us": 3701}, ["warm_turn"]),
        ({"peak_heap": 5025}, ["peak_heap"]),
        ({"stack_used": 5201}, ["stack"]),
        ({"search_allocations_warmed": 1}, ["allocations"]),
    ],
)
def test_judge_board_at_the_limits(change, missed):
    assert judge_board([BASE, BASE | change])[1]["missed"] == missed


def test_judge_board_needs_the_reference_first():
    with pytest.raises(ValueError, match="usem-d64-f32"):
        judge_board([BASE | {"variant": "usem-v8k-d64-int8-row"}, BASE])


SIZES = {
    "v16k-d32": 824_616,
    "v8k-d64": 666_244,
    "v16k-d64": 1_336_616,
    "v8k-d128": 1_178_244,
}


def board(scores, **changes):
    runs = [BASE]
    for shape, chosen in representatives(scores).items():
        for encoding in ("f32", "int8-row"):
            run = BASE | {
                "variant": f"usem-{shape}-{encoding}",
                "shape": shape,
                "encoding": encoding,
                "candidate": chosen["candidate"],
            }
            change = changes.get(shape.replace("-", "_"), {})
            runs.append(run | (change if encoding == "int8-row" else {}))
    return runs


def sizes():
    return {
        f"{name}-int8-row": SIZES[STARTS[name.rsplit("-", 1)[0]]] for name in CANDIDATES
    }


def test_select_shapes_prefers_retrieval_then_bytes():
    scores = validation(v8k_d128_widened_trained={"hit": 0.61})
    budgets = select_shapes(scores, board(scores), sizes())["budgets"]
    assert budgets["1m"]["verdict"] == "recommend"
    assert budgets["1m"]["candidate"] == "v8k-d128-widened-trained"
    assert budgets["1m"]["control"] == "v16k-d64-copied-start"
    assert budgets["500k"]["shape"] == "v8k-d64"  # equal Hit@3, fewer bytes


def test_select_shapes_breaks_equal_bytes_by_warm_search():
    scores = validation()
    runs = board(scores, v8k_d64={"search_warm_us": 600})
    even = dict.fromkeys(sizes(), 700_000)
    assert select_shapes(scores, runs, even)["budgets"]["500k"]["shape"] == "v16k-d32"


def test_select_shapes_drops_a_shape_that_misses_the_board():
    scores = validation(v8k_d128_widened_trained={"hit": 0.70})
    runs = board(scores, v8k_d128={"peak_heap": 6608})
    budget = select_shapes(scores, runs, sizes())["budgets"]["1m"]
    assert budget["shape"] == "v16k-d64"
    assert budget["missed"] == {"v16k-d64": [], "v8k-d128": ["peak_heap"]}


def test_select_shapes_names_the_closest_shape_when_blocked():
    worse = {"hit": 0.70, "missed": ["routing_accuracy", "wrong_actions"]}
    near = {"hit": 0.60, "missed": ["wrong_actions"]}
    scores = validation(
        v16k_d32_pca_start=worse,
        v16k_d32_teacher_start=worse,
        v16k_d32_pca_trained=worse,
        v16k_d32_teacher_trained=worse,
        v8k_d64_copied_start=near,
        v8k_d64_copied_trained=near,
    )
    budget = select_shapes(scores, board(scores), sizes())["budgets"]["500k"]
    assert (budget["verdict"], budget["shape"]) == ("blocker", "v8k-d64")
    assert budget["missed"]["v8k-d64"] == ["wrong_actions"]


@pytest.mark.parametrize("stale", ["other candidate", "missing"])
def test_select_shapes_refuses_a_stale_board_run(stale):
    scores = validation()
    runs = board(scores)
    index = next(
        i for i, r in enumerate(runs) if r["variant"] == "usem-v8k-d64-int8-row"
    )
    if stale == "missing":
        del runs[index]
    else:
        runs[index] = runs[index] | {"candidate": "v8k-d64-copied-trained"}
    with pytest.raises(ValueError, match="v8k-d64"):
        select_shapes(scores, runs, sizes())


def test_confirm_keeps_the_choice_and_lists_test_misses():
    scores = validation()
    selection = select_shapes(scores, board(scores), sizes())
    test = validation(v8k_d64_copied_start={"hit": 0.60, "missed": ["wrong_actions"]})

    budget = confirm(selection, test)["budgets"]["500k"]

    assert (budget["verdict"], budget["shape"]) == ("recommend", "v8k-d64")
    assert budget["test_shortfalls"] == ["wrong_actions"]
    assert budget["control_test_shortfalls"] == []
