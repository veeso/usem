import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from usem_embedded.embed import StaticTable
from usem_embedded.evaluate import (
    best_run,
    hit_at_k,
    paired_bootstrap,
    routing,
    shortfalls,
)


def table_model(rows: dict[str, list[float]]) -> StaticTable:
    """One word per row, so a text's vector is exactly the row written for it."""
    tokens = ["[UNK]", *rows]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    width = len(next(iter(rows.values())))
    table = np.array([[0.0] * width, *rows.values()], dtype=np.float32)
    return StaticTable(tokenizer, table, 0)


def query(a: float, b: float) -> list[float]:
    """A unit row whose cosine to intent A is `a` and to intent B is `b`."""
    return [a, b, 0.0, float(np.sqrt(1 - a * a - b * b))]


EXAMPLES = {"alpha": ["x"], "beta": ["y"], "gamma": ["z"]}


@pytest.fixture
def model() -> StaticTable:
    return table_model(
        {
            "x": [1, 0, 0, 0],
            "y": [0, 1, 0, 0],
            "z": [0, 0, 1, 0],
            "low": query(0.19, 0.0),
            "close": query(0.5, 0.36),
            "clear": query(0.5, 0.2),
            "alone": query(0.25, 0.15),
        }
    )


def command(text, intent="alpha", negative=False):
    return {"id": text, "text": text, "intent": intent, "negative": negative}


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("low", False),  # best score 0.19 is below 0.20
        ("close", False),  # margin 0.14 is below 0.15
        ("clear", True),
        ("alone", True),  # the runner up is not viable, so no margin applies
        ("☃", False),  # no known token
        ("clear ☃ ☃", False),  # known-token ratio below 0.5
    ],
)
def test_routing_policy_rejects_low_and_close_scores(model, text, accepted):
    score = routing(model, [command(text)], EXAMPLES)

    assert score.accuracy == float(accepted)


def test_wrong_action_counts_accepted_negatives(model):
    commands = [
        command("clear"),
        command("x", intent="beta"),
        command("clear", negative=True) | {"id": "n1"},
        command("low", negative=True) | {"id": "n2"},
    ]

    score = routing(model, commands, EXAMPLES)

    assert (score.accuracy, score.wrong_actions) == (0.5, 1)
    assert score.outcomes == {"clear": True, "x": False, "n1": False, "n2": True}


def test_hit_at_3_known_answer():
    model = table_model(
        {
            "q": [1.0, 0.0],
            "p1": [1.0, 0.0],
            "p2": [0.9, 0.1],
            "p3": [0.8, 0.2],
            "p4": [0.7, 0.3],
        }
    )
    passages = [{"id": name, "text": name} for name in ("p4", "p2", "p1", "p3")]
    queries = [
        {"id": f"q{rank}", "text": "q", "passage_ids": [answer]}
        for rank, answer in ((1, "p1"), (3, "p3"), (4, "p4"))
    ]

    score = hit_at_k(model, queries, passages)

    assert score.outcomes == {"q1": True, "q3": True, "q4": False}
    assert score.hit_rate == pytest.approx(2 / 3)


def test_paired_bootstrap_identical_is_zero():
    outcomes = np.array([1, 0, 1, 1, 0])

    assert paired_bootstrap(outcomes, outcomes) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("accuracy", "hit", "wrong", "missed"),
    [
        (0.49, 0.80, 3, []),
        (0.47, 0.80, 3, ["routing_accuracy"]),  # more than 2 points below 0.50
        (0.50, 0.75, 3, ["hit_at_3"]),
        (0.50, 0.80, 4, ["wrong_actions"]),
    ],
)
def test_shortfalls_apply_the_quality_limits(accuracy, hit, wrong, missed):
    control = {"routing_accuracy": 0.50, "hit_at_3": 0.80, "wrong_actions": 3}
    candidate = {"routing_accuracy": accuracy, "hit_at_3": hit, "wrong_actions": wrong}

    assert shortfalls(candidate, control) == missed


def test_shortfalls_use_the_given_loss_limit():
    control = {"routing_accuracy": 0.40, "hit_at_3": 0.60, "wrong_actions": 10}
    candidate = control | {"hit_at_3": 0.575}

    assert shortfalls(candidate, control) == ["hit_at_3"]
    assert shortfalls(candidate, control, max_loss=0.05) == []


def run(name, accuracy, hit, missed):
    return {
        "name": name,
        "routing_accuracy": accuracy,
        "hit_at_3": hit,
        "shortfalls": missed,
    }


def test_best_run_prefers_runs_within_the_limits():
    strong = run("strong", 0.9, 0.9, ["wrong_actions"])
    within = run("within", 0.7, 0.6, [])

    assert best_run([strong, within, run("weak", 0.5, 0.5, [])])["name"] == "within"
    assert best_run([strong, run("weak", 0.1, 0.1, ["hit_at_3"])])["name"] == "strong"
