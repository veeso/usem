import json

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from conftest import TINY_VOCAB, plan_of, tiny_tokenizer, write_dataset
from usem_embedded import align
from usem_embedded.align import (
    AlignRecipe,
    align_rows,
    load_multilingual,
    parallel_texts,
    pieces_table,
    start_rows,
)
from usem_embedded.embed import StaticTable, embed, encode_ids, load_model, sha256_file

TEXTS = ["lamp", "dim lamp", "a b", "lamps", "dim", "b lamp", "a dim"]


def test_pieces_take_the_row_of_the_same_piece_or_the_mean(tiny_model):
    multilingual = load_model(tiny_model)
    table = pieces_table(tiny_model / "tokenizer.json", multilingual).table
    ids = {token: index for index, token in enumerate(TINY_VOCAB)}

    assert np.allclose(table[ids["lamp"]], multilingual.table[ids["lamp"]])
    # `a` is a token of its own there, so `##a` takes its row.
    assert np.allclose(table[ids["##a"]], multilingual.table[ids["a"]])


UNIGRAM = [
    ("[PAD]", 0.0),
    ("[UNK]", 0.0),
    ("▁lamp", -1.0),
    ("lamp", -2.0),
    ("▁", -4.0),
    ("a", -5.0),
    ("m", -5.0),
    ("p", -5.0),
]


@pytest.fixture
def unigram(tmp_path, monkeypatch):
    """A Unigram model like Potion multilingual, whose words start with `▁`."""
    folder = tmp_path / "unigram"
    folder.mkdir()
    tokenizer = Tokenizer(models.Unigram(UNIGRAM, unk_id=1))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.save(str(folder / "tokenizer.json"))
    table = np.random.default_rng(3).normal(size=(len(UNIGRAM), 6))
    save_file({"embeddings": table.astype(np.float32)}, folder / "model.safetensors")
    monkeypatch.setattr(
        align,
        "MULTILINGUAL_SHA256",
        {
            name: sha256_file(folder / name)
            for name in ("model.safetensors", "tokenizer.json")
        },
    )
    return folder


def test_multilingual_keeps_its_first_columns_and_unigram_tokenizer(unigram):
    model = load_multilingual(unigram, dim=4)

    assert model.table.shape == (len(UNIGRAM), 4)
    assert model.unk_id == 1
    assert encode_ids(model, "lamp") == [2]


def test_a_word_piece_is_split_by_the_tokenizer_not_looked_up(tiny_model, unigram):
    multilingual = load_multilingual(unigram, dim=4)
    table = pieces_table(tiny_model / "tokenizer.json", multilingual).table
    ids = {token: index for index, token in enumerate(TINY_VOCAB)}

    # `lamp` starts a word, so it is `▁lamp` there and not the `lamp` inside words.
    assert np.allclose(table[ids["lamp"]], multilingual.table[2])
    assert np.allclose(table[ids["##a"]], multilingual.table[5])
    # `dim` is split into `▁` and unknown letters: the mean leaves `[UNK]` out.
    assert np.allclose(table[ids["dim"]], multilingual.table[[4, 6]].mean(axis=0))


def test_parallel_texts_join_train_records_by_id(tmp_path):
    (tmp_path / "en").mkdir()
    (tmp_path / "it").mkdir()
    english = write_dataset(tmp_path / "en")
    other = write_dataset(tmp_path / "it")
    path = other / "data" / "commands.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["text"] = f"it {row['id']}"
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))

    ours, theirs = parallel_texts(english, other)

    assert dict(zip(ours, theirs, strict=True)) == {
        "set uart2 low": "it cmd-train",
        "the motor reads uart2": "the motor reads uart2",
    }


@pytest.fixture
def aligned(tiny_model):
    """Targets that some 3-wide rows reach exactly."""
    path = tiny_model / "tokenizer.json"
    wanted = np.random.default_rng(1).normal(size=(len(TINY_VOCAB), 3))
    target = embed(StaticTable(tiny_tokenizer(), wanted.astype(np.float32), 1), TEXTS)
    pieces = load_model(tiny_model)
    start = start_rows(plan_of(TINY_VOCAB), pieces, path, TEXTS, target, ridge=1.0)
    return path, start, target


def test_alignment_moves_texts_towards_their_targets(aligned):
    path, start, target = aligned
    # The tiny rows are large, so Adam at the default lr needs many steps.
    recipe = AlignRecipe(lr=0.05, epochs=800, batch_size=4)

    rows = align_rows(path, start, TEXTS, target, recipe)

    def cosine(table):
        vectors = embed(StaticTable(tiny_tokenizer(), table, 1), TEXTS)
        return float((vectors * target).sum(axis=1).mean())

    assert start.shape == rows.shape == (len(TINY_VOCAB), 3)
    assert cosine(rows) > max(cosine(start), 0.95)
    assert np.array_equal(rows[1], start[1])
    assert np.array_equal(rows, align_rows(path, start, TEXTS, target, recipe))
