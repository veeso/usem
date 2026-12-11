from collections import Counter

import numpy as np
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from conftest import TINY_VOCAB, write_dataset
from usem_embedded.coverage import (
    case_subsets,
    count_split_words,
    is_identifier,
    reserved_names,
    split_words,
    subset_scores,
    text_coverage,
    text_sets,
)
from usem_embedded.embed import StaticTable, load_model


def without_token(model: StaticTable, token: str) -> StaticTable:
    vocab = [t for t in TINY_VOCAB if t != token]
    tokenizer = Tokenizer(
        models.WordPiece({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]")
    )
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    rows = np.delete(model.table, TINY_VOCAB.index(token), axis=0)
    return StaticTable(tokenizer, rows, unk_id=1)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("gpio12", True),
        ("k77", True),
        ("8n1", True),
        ("9600", False),
        ("lamp", False),
        ("²", False),
    ],
)
def test_is_identifier(word, expected):
    assert is_identifier(word) is expected


def test_reserved_names_reads_every_slot(tmp_path):
    dataset = write_dataset(tmp_path)

    assert reserved_names(dataset / "authored/families.yaml") == {"rover-9"}


def test_identifiers_exclude_words_seen_in_train(tmp_path, tiny_model):
    dataset = write_dataset(tmp_path)

    sets = text_sets(
        dataset, dataset / "authored/families.yaml", load_model(tiny_model)
    )

    assert sets["identifiers"] == ["gpio12"]
    assert sets["names"] == ["rover-9"]
    assert sets["squad"] == ["what is a lamp", "a lamp"]


def test_text_coverage_counts_pieces_and_unknowns(tiny_model):
    result = text_coverage(load_model(tiny_model), ["lamp dim", "lamps zz"])

    assert result["pieces_per_text"] == 2.5  # [lamp, dim] and [lamp, ##s, [UNK]]
    assert result["unk_rate"] == round(1 / 5, 6)


def test_split_words_lists_words_the_smaller_vocabulary_breaks(tiny_model):
    reference = load_model(tiny_model)
    smaller = without_token(reference, "lamp")

    lost = split_words(smaller, reference, Counter({"lamp": 3, "dim": 2}))

    assert lost == [{"word": "lamp", "count": 3, "pieces": ["l", "##a", "##m", "##p"]}]


def test_count_split_words_ignores_the_listing_limit(tiny_model):
    reference = load_model(tiny_model)
    smaller = without_token(reference, "lamp")
    words = Counter({"lamp": 3, "dim": 2})

    assert split_words(smaller, reference, words, limit=0) == []
    assert count_split_words(smaller, reference, words) == 1


def test_case_subsets(tmp_path, tiny_model):
    dataset = write_dataset(tmp_path)

    subsets = case_subsets(
        dataset, "test", dataset / "authored/families.yaml", load_model(tiny_model)
    )

    assert subsets["unseen_names"] == {"cmd-rover"}
    assert subsets["identifiers"] == {"cmd-gpio"}
    assert subsets["reserved_documents"] == {"q-twai"}


def test_subset_scores():
    result = {
        "outcomes": {
            "routing_accuracy": {"a": True, "b": False},
            "hit_at_3": {"q": True},
        }
    }

    scores = subset_scores(result, {"names": {"a", "b"}})

    assert scores["names"]["routing_accuracy"] == {"cases": 2, "score": 0.5}
    assert scores["names"]["hit_at_3"] == {"cases": 0, "score": None}


def test_subset_scores_empty_subset():
    result = {"outcomes": {"routing_accuracy": {}, "hit_at_3": {}}}

    scores = subset_scores(result, {"names": set()})

    assert scores["names"]["routing_accuracy"] == {"cases": 0, "score": None}
