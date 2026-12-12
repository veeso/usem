import json
import shutil
from dataclasses import asdict

import numpy as np
import pytest

from conftest import write_dataset
from usem_embedded import retrain
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.evaluate import Cases, objective
from usem_embedded.quantize import decode, encode
from usem_embedded.retrain import (
    SHAPES,
    check_inputs,
    choose_recipe,
    clearly_beats,
    decide,
    export_shape,
    score_retrain,
    score_run,
    widen_rows,
)
from usem_embedded.train import Recipe
from usem_embedded.vocab import SPECIALS, VocabPlan


def fake_teacher(tokens):
    """A deterministic 16-wide vector per token, so PCA has something to reduce."""
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(16,))
    return np.stack(
        [basis * (i + 1) + rng.normal(size=16) for i, _ in enumerate(tokens)]
    )


def plan_of(tokens):
    return VocabPlan(
        tokens=tuple(tokens),
        source_ids=(None,) * len(tokens),
        ranks=tuple(range(len(tokens))),
        stats={},
    )


TOKENS = [*SPECIALS, "pump", "motor", "valve", "lamp", "dim", "##s", "reset", "log"]


def test_widen_rows_keeps_copied_columns_and_zeroes_specials():
    rows = np.arange(len(TOKENS) * 4, dtype=np.float32).reshape(-1, 4) + 1
    wide, _ = widen_rows(rows, plan_of(TOKENS), 8, encode=fake_teacher)
    assert wide.shape == (len(TOKENS), 8) and wide.dtype == np.float32
    np.testing.assert_array_equal(wide[:, :4], rows)
    np.testing.assert_array_equal(wide[: len(SPECIALS), 4:], 0)


def test_widen_rows_scales_the_added_block_to_the_copied_norm():
    rows = np.full((len(TOKENS), 4), 70.0, dtype=np.float32)
    wide, scale = widen_rows(rows, plan_of(TOKENS), 8, encode=fake_teacher)
    body = slice(len(SPECIALS), None)
    copied = np.linalg.norm(wide[body, :4], axis=1).mean()
    added = np.linalg.norm(wide[body, 4:], axis=1).mean()
    assert scale > 0
    np.testing.assert_allclose(added, copied, rtol=1e-5)


@pytest.mark.parametrize("width", [3, 4])
def test_widen_rows_refuses_a_width_that_adds_nothing(width):
    rows = np.ones((len(TOKENS), 4), dtype=np.float32)
    with pytest.raises(ValueError, match="wider"):
        widen_rows(rows, plan_of(TOKENS), width, encode=fake_teacher)


def test_check_inputs_refuses_a_changed_file(tmp_path):
    folder = tmp_path / "v4k-f32"
    folder.mkdir()
    (folder / "plan.json").write_text("{}")
    good = {"v4k-f32": {"plan.json": sha256_file(folder / "plan.json")}}
    check_inputs(tmp_path, good)
    (folder / "plan.json").write_text("{ }")
    with pytest.raises(ModelError, match="plan.json"):
        check_inputs(tmp_path, good)


CONTROL = {"routing_accuracy": 0.20, "hit_at_3": 0.60, "wrong_actions": 10}


def run(shape, negatives, lr, epochs, wrong, routing, hit):
    summary = {"routing_accuracy": routing, "hit_at_3": hit, "wrong_actions": wrong}
    return {
        "shape": shape,
        "recipe": asdict(Recipe(lr=lr, epochs=epochs, negatives=negatives)),
        "int8-row": summary | {"objective": objective(summary)},
    }


def pair(negatives, lr, epochs, a, b):
    return [
        run("v4k-d128", negatives, lr, epochs, *a),
        run("v8k-d64", negatives, lr, epochs, *b),
    ]


def test_choose_recipe_prefers_qualified_then_objective():
    runs = [
        *pair("triplet", 0.05, 1, (10, 0.20, 0.60), (9, 0.20, 0.60)),
        *pair("margin", 0.2, 3, (12, 0.30, 0.80), (9, 0.30, 0.80)),  # 4k too many
        *pair("margin", 1.0, 1, (8, 0.22, 0.62), (10, 0.22, 0.62)),
    ]
    chosen = choose_recipe(runs, CONTROL)
    assert (chosen.negatives, chosen.lr, chosen.epochs) == ("margin", 1.0, 1)


def test_choose_recipe_never_picks_the_none_mode():
    runs = [
        *pair("none", 0.05, 1, (0, 0.90, 0.90), (0, 0.90, 0.90)),
        *pair("triplet", 0.2, 1, (11, 0.20, 0.60), (11, 0.20, 0.60)),
    ]
    assert choose_recipe(runs, CONTROL).negatives == "triplet"


def test_choose_recipe_falls_back_to_fewest_wrong_actions():
    runs = [
        *pair("triplet", 0.05, 1, (14, 0.30, 0.70), (11, 0.30, 0.70)),
        *pair("margin", 0.05, 1, (12, 0.10, 0.50), (12, 0.10, 0.50)),
    ]
    assert choose_recipe(runs, CONTROL).negatives == "margin"


def test_choose_recipe_breaks_ties_by_rate_then_epochs_then_mode():
    same = ((10, 0.20, 0.60), (10, 0.20, 0.60))
    runs = [
        *pair("margin", 0.05, 1, *same),
        *pair("triplet", 0.05, 3, *same),
        *pair("triplet", 0.05, 1, *same),
        *pair("triplet", 0.2, 1, *same),
    ]
    chosen = choose_recipe(runs, CONTROL)
    assert (chosen.negatives, chosen.lr, chosen.epochs) == ("triplet", 0.05, 1)


def test_choose_recipe_skips_a_recipe_with_a_failed_run():
    failed = pair("margin", 1.0, 1, (0, 0.90, 0.90), (0, 0.90, 0.90))
    failed[1] = {"shape": "v8k-d64", "recipe": failed[1]["recipe"], "failed": "x"}
    runs = [*failed, *pair("triplet", 0.2, 1, (11, 0.20, 0.60), (11, 0.20, 0.60))]
    assert choose_recipe(runs, CONTROL).negatives == "triplet"


EIGHT = {"routing_accuracy": 0.20, "hit_at_3": 0.60, "wrong_actions": 10}


@pytest.mark.parametrize(
    ("change", "beats"),
    [
        ({"hit_at_3": 0.61}, True),
        ({"hit_at_3": 0.6099}, False),
        ({"hit_at_3": 0.65, "wrong_actions": 11}, False),
        ({"hit_at_3": 0.65, "routing_accuracy": 0.19}, True),
        ({"hit_at_3": 0.65, "routing_accuracy": 0.189}, False),
    ],
)
def test_clearly_beats(change, beats):
    assert clearly_beats(EIGHT | change, EIGHT) is beats


def scores(four_short, four, eight=EIGHT):
    return {
        "results": {
            "v4k-d128-int8-row": four
            | {"against_reference": {"shortfalls": four_short}},
            "v8k-d64-int8-row": eight | {"against_reference": {"shortfalls": []}},
        }
    }


@pytest.mark.parametrize(
    ("validation", "test", "verdict", "blocker"),
    [
        (scores([], EIGHT | {"hit_at_3": 0.62}), scores([], EIGHT), "keep", None),
        (
            scores(["wrong_actions"], EIGHT | {"hit_at_3": 0.62}),
            scores([], EIGHT),
            "drop",
            "validation limits: wrong_actions",
        ),
        (
            scores([], EIGHT),
            scores([], EIGHT),
            "drop",
            "does not clearly beat trained 8,000 × 64",
        ),
        (
            scores([], EIGHT | {"hit_at_3": 0.62}),
            scores(["hit_at_3"], EIGHT),
            "drop",
            "test limits: hit_at_3",
        ),
    ],
)
def test_decide_applies_the_stop_rule_in_order(validation, test, verdict, blocker):
    decision = decide(validation, test)
    assert (decision["verdict"], decision["blocker"]) == (verdict, blocker)


def test_score_run_records_non_finite_rows(tiny_model, tmp_path):
    rows = load_model(tiny_model).table.copy()
    rows[6, 0] = np.nan
    cases = Cases(write_dataset(tmp_path / "data"), "test")
    entry = score_run(
        "v4k-d64",
        Recipe(lr=1.0, epochs=1, negatives="margin"),
        rows,
        tiny_model / "tokenizer.json",
        cases,
        CONTROL,
        tmp_path / "out",
    )
    assert entry["failed"] == "non-finite rows" and "int8-row" not in entry


def test_export_shape_writes_both_encodings_with_the_plan(tiny_model, tmp_path):
    source = tmp_path / "vocab" / "v4k-f32"
    shutil.copytree(tiny_model, source)
    (source / "plan.json").write_text('{"tokens": []}')
    rows = load_model(tiny_model).table
    recipe = Recipe(lr=0.05, epochs=1, negatives="triplet")

    export_shape(
        "v4k-d64",
        rows,
        recipe,
        {"source": "v4k-f32"},
        tmp_path / "vocab",
        tmp_path / "lab",
    )

    f32, int8 = tmp_path / "lab" / "v4k-d64-f32", tmp_path / "lab" / "v4k-d64-int8-row"
    np.testing.assert_array_equal(load_model(f32).table, rows)
    np.testing.assert_array_equal(
        load_model(int8).table, decode(encode(rows, "int8-row"))
    )
    for folder, encoding in ((f32, "f32"), (int8, "int8-row")):
        recipe_json = json.loads((folder / "recipe.json").read_text())
        assert recipe_json["shape"] == "v4k-d64" and recipe_json["encoding"] == encoding
        assert recipe_json["recipe"]["negatives"] == "triplet"
        assert (folder / "plan.json").read_text() == '{"tokens": []}'


def test_score_retrain_judges_each_shape_by_its_limit(
    tiny_model, tmp_path, monkeypatch
):
    dataset = write_dataset(tmp_path / "data")
    rows = load_model(tiny_model).table
    for shape in ("v4k-d128", "v8k-d64"):
        source = tmp_path / "vocab" / SHAPES[shape][0]
        if not source.exists():
            shutil.copytree(tiny_model, source)
            (source / "plan.json").write_text("{}")
        export_shape(
            shape,
            rows,
            Recipe(lr=0.05, epochs=1),
            {},
            tmp_path / "vocab",
            tmp_path / "lab",
        )
    seen = []
    real = retrain.shortfalls
    monkeypatch.setattr(
        retrain, "shortfalls", lambda c, r, m: seen.append(m) or real(c, r, m)
    )

    result = score_retrain(tiny_model, tmp_path / "lab", dataset, "test")

    assert set(seen) == {0.03}
    assert set(result["results"]) == {
        "reference",
        "v4k-d128-f32",
        "v4k-d128-int8-row",
        "v8k-d64-f32",
        "v8k-d64-int8-row",
    }
    assert set(result["against_control"]) == {"f32", "int8-row"}
    assert set(result["precision"]) == {"v4k-d128", "v8k-d64"}
    assert "unseen_names" in result["subsets"]["v4k-d128-int8-row"]
