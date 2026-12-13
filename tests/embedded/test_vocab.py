import json
import random
import string

import numpy as np
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from usem_embedded.embed import StaticTable, encode_ids
from usem_embedded.vocab import (
    ASCII,
    SPECIALS,
    build_vocab,
    english_piece,
    write_tokenizer,
)

WORDS = [
    "motor",
    "valve",
    "pump",
    "sensor",
    "over",
    "##heat",
    "##ing",
    "the",
    "reset",
    "log",
]
ALPHABET = string.ascii_lowercase + string.digits
POTION_VOCAB = [
    *SPECIALS,
    *ALPHABET,
    *(f"##{c}" for c in ALPHABET),
    ".",
    *WORDS,
    *(f"filler{n}" for n in range(20)),
]
SIZE = len(SPECIALS) + 2 * len(ALPHABET) + 12


def potion_tokenizer() -> Tokenizer:
    vocab = {token: index for index, token in enumerate(POTION_VOCAB)}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.add_special_tokens(list(SPECIALS))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 101), ("[SEP]", 102)]
    )
    return tokenizer


@pytest.fixture
def potion() -> StaticTable:
    table = np.zeros((len(POTION_VOCAB), 4), np.float32)
    return StaticTable(potion_tokenizer(), table, unk_id=1)


def texts(overheat: int = 25) -> dict:
    return {
        "robotics": ["the motor reset log. " * 10, "overheat " * overheat],
        "smart-home": ["the valve pump sensor. " * 10],
    }


def test_size_and_specials(potion):
    plan = build_vocab(potion, texts(), SIZE)

    assert len(plan.tokens) == len(set(plan.tokens)) == SIZE
    assert plan.tokens[:5] == SPECIALS
    assert sorted(plan.ranks) == list(range(SIZE))
    assert [i is None for i in plan.source_ids] == [
        t not in POTION_VOCAB for t in plan.tokens
    ]


def test_every_word_over_kept_alphabet_decomposes(potion, tmp_path):
    plan = build_vocab(potion, texts(), SIZE)
    alphabet = [c for c in ALPHABET if c in plan.tokens and f"##{c}" in plan.tokens]
    assert alphabet == list(ALPHABET)
    vocab = {token: index for index, token in enumerate(plan.tokens)}
    model = StaticTable(
        Tokenizer(models.WordPiece(vocab, unk_token="[UNK]")),
        np.zeros((SIZE, 4), np.float32),
        unk_id=1,
    )
    rng = random.Random(0)

    for _ in range(1000):
        word = "".join(rng.choices(alphabet, k=rng.randint(1, 20)))
        assert 1 not in encode_ids(model, word, keep_unk=True), word


@pytest.mark.parametrize(("repetitions", "selected"), [(25, True), (19, False)])
def test_new_word_selected(potion, repetitions, selected):
    plan = build_vocab(potion, texts(repetitions), SIZE)

    assert ("overheat" in plan.tokens) is selected


def test_sectors_weigh_equally(potion):
    sectors = texts()
    doubled = sectors | {"smart-home": sectors["smart-home"] * 2}

    first = build_vocab(potion, sectors, SIZE)
    second = build_vocab(potion, doubled, SIZE)

    assert (first.tokens, first.ranks) == (second.tokens, second.ranks)


def test_tokenizer_loads_in_tokenizers_and_matches_plan(potion, tmp_path):
    plan = build_vocab(potion, texts(), SIZE, {"squad": ["the filler9 motor"]})
    potion_json = tmp_path / "potion.json"
    potion.tokenizer.save(str(potion_json))

    write_tokenizer(plan, potion_json, tmp_path / "tokenizer.json")

    tokenizer = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    vocab = tokenizer.get_vocab()
    assert tuple(sorted(vocab, key=vocab.__getitem__)) == plan.tokens
    assert tokenizer.encode("motor").ids == [2, vocab["motor"], 3]
    assert plan.stats["squad"]["after"]["unk_rate"] == 0.0
    assert plan.stats["dropped_words"] == ["filler9"]


def test_tokenizer_names_its_model_type_when_the_source_does_not(potion, tmp_path):
    plan = build_vocab(potion, texts(), SIZE)
    source = json.loads(potion.tokenizer.to_str())
    source["model"].pop("type", None)
    potion_json = tmp_path / "source.json"
    potion_json.write_text(json.dumps(source), encoding="utf-8")

    write_tokenizer(plan, potion_json, tmp_path / "tokenizer.json")

    written = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    assert written["model"]["type"] == "WordPiece"


def test_unused_slots_go_to_rows_near_the_embedded_text(potion):
    table = np.zeros((len(POTION_VOCAB), 4), np.float32)
    table[:, 1] = 1
    for word in ("motor", "valve", "pump", "sensor", "the", "reset", "log", "filler9"):
        table[POTION_VOCAB.index(word)] = [1, 0, 0, 0]
    related = StaticTable(potion.tokenizer, table, unk_id=1)
    size = len(SPECIALS) + len(ALPHABET) * 2 + 1 + len(["overheat"]) + 10

    plan = build_vocab(related, texts(), size)

    assert "filler9" in plan.tokens
    assert "filler5" not in plan.tokens
    # "overheat" is one token now, so its two former pieces gave up their slots.
    assert not {"over", "##heat"} & set(plan.tokens)


FOREIGN = ["ᚠ", "##ᚠ", "中", "##中"]


@pytest.fixture
def mixed() -> StaticTable:
    vocab = [*POTION_VOCAB, *FOREIGN]
    tokenizer = Tokenizer(
        models.WordPiece({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]")
    )
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return StaticTable(tokenizer, np.zeros((len(vocab), 4), np.float32), unk_id=1)


@pytest.mark.parametrize(
    ("token", "english"),
    [
        ("motor", True),
        ("##ing", True),
        ("°c", True),
        ("##°", True),
        ("中", False),
        ("##ᚠ", False),
    ],
)
def test_english_piece(token, english):
    alphabet = frozenset(ASCII) | {"°"}
    assert english_piece(token, alphabet) is english


def test_english_filler_keeps_out_foreign_pieces(mixed):
    everything = len(POTION_VOCAB) + 1  # every English token and "overheat"

    plan = build_vocab(mixed, texts(), everything, english_filler=True)

    assert not set(FOREIGN) & set(plan.tokens)
    assert plan.stats["filler"] > 0


def test_english_filler_refuses_size_it_cannot_fill(mixed):
    with pytest.raises(ValueError, match="cannot fill"):
        build_vocab(mixed, texts(), len(POTION_VOCAB) + 2, english_filler=True)


def test_default_still_fills_with_foreign_pieces(mixed):
    plan = build_vocab(mixed, texts(), len(POTION_VOCAB) + 2)

    assert set(FOREIGN) & set(plan.tokens)
