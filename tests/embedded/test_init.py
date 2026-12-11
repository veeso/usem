import numpy as np
import pytest
from tokenizers import Tokenizer, models

from usem_embedded.distill import distill_rows
from usem_embedded.embed import StaticTable
from usem_embedded.init import transfer_rows
from usem_embedded.vocab import VocabPlan

POTION = ["[UNK]", "over", "##heat", "motor", "unused"]


@pytest.fixture
def potion() -> StaticTable:
    vocab = {token: index for index, token in enumerate(POTION)}
    table = np.arange(len(POTION) * 4, dtype=np.float32).reshape(len(POTION), 4)
    return StaticTable(Tokenizer(models.WordPiece(vocab, unk_token="[UNK]")), table, 0)


def plan(tokens, source_ids) -> VocabPlan:
    return VocabPlan(tuple(tokens), tuple(source_ids), tuple(range(len(tokens))), {})


def test_kept_rows_are_copied(potion):
    rows = transfer_rows(plan(["[UNK]", "motor", "over"], [0, 3, 1]), potion)

    np.testing.assert_array_equal(rows, potion.table[[0, 3, 1]])
    assert rows.dtype == np.float32


def test_new_word_is_mean_of_pieces(potion):
    rows = transfer_rows(plan(["[UNK]", "overheat"], [0, None]), potion)

    np.testing.assert_allclose(rows[1], potion.table[[1, 2]].mean(axis=0))


def test_distill_shape_and_determinism():
    tokens = [f"token{n}" for n in range(100)]
    teacher = np.random.default_rng(0).normal(size=(len(tokens), 96)).astype(np.float32)
    ranked = plan(tokens, range(len(tokens)))

    first = distill_rows(ranked, "stub", "stub", encode=lambda _: teacher)
    second = distill_rows(ranked, "stub", "stub", encode=lambda _: teacher)

    assert first.shape == (100, 64) and first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    # The most frequent token is weighted down, the rarest least.
    uniform = distill_rows(
        ranked, "stub", "stub", sif_coefficient=1e9, encode=lambda _: teacher
    )
    weights = np.linalg.norm(first, axis=1) / np.linalg.norm(uniform, axis=1)
    assert weights[0] < weights[-1] < 1
