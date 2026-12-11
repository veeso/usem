import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from conftest import write_dataset
from usem_embedded import sizes
from usem_embedded.embed import ModelError, StaticTable, load_model, sha256_file
from usem_embedded.image import V1Header, write_image
from usem_embedded.quantize import decode, encode
from usem_embedded.sizes import (
    ALIGNMENT_TEXTS,
    ENCODINGS,
    SIZES,
    against_reference,
    aligned_rows,
    build_sizes,
    check_alignment,
    score_sizes,
    select,
    variant_name,
    write_manifest,
)
from usem_embedded.vocab import SPECIALS, VocabPlan, read_plan

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
WORDS = ["motor", "valve", "pump", "lamp", "dim", "the", "reset", "log"]
POTION_TOKENS = [
    *SPECIALS,
    *ALPHABET,
    *(f"##{c}" for c in ALPHABET),
    ".",
    *WORDS,
    *(f"filler{n}" for n in range(20)),
]
# The same tokens in another order, so that an id of one is not an id of the other.
REFERENCE_TOKENS = [*SPECIALS, *reversed(POTION_TOKENS[len(SPECIALS) :])]
SMALL, LARGE = 90, 100
V1 = V1Header(SMALL, 4, 1, 100, b"vocab")


def tokenizer(vocab: list[str]) -> Tokenizer:
    result = Tokenizer(
        models.WordPiece({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]")
    )
    result.normalizer = normalizers.BertNormalizer(lowercase=True)
    result.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    result.add_special_tokens(list(SPECIALS))
    result.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return result


def model_of(vocab: list[str], first: float) -> StaticTable:
    """Row `i` holds `first + 4i .. first + 4i + 3`, so no two rows are alike."""
    table = first + np.arange(4 * len(vocab), dtype=np.float32).reshape(-1, 4)
    return StaticTable(tokenizer(vocab), table, unk_id=1)


def save(model: StaticTable, folder: Path) -> Path:
    folder.mkdir(parents=True)
    model.tokenizer.save(str(folder / "tokenizer.json"))
    save_file({"embeddings": model.table}, folder / "model.safetensors")
    return folder


@pytest.fixture
def reference() -> StaticTable:
    return model_of(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "x", "lamp", "##s"], 1000
    )


@pytest.fixture
def potion() -> StaticTable:
    return model_of(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "##s", "dim", "lamp", "y"], 0
    )


@pytest.fixture
def tiny_inputs(tmp_path, monkeypatch) -> tuple[Path, Path, Path]:
    reference = save(model_of(REFERENCE_TOKENS, 1000), tmp_path / "reference")
    potion = save(model_of(POTION_TOKENS, 0), tmp_path / "potion")
    # Neither tiny model can match the pinned checksums, so the pins become theirs.
    monkeypatch.setattr(sizes, "check_reference", lambda folder: None)
    monkeypatch.setattr(
        sizes, "POTION_MODEL_SHA256", sha256_file(potion / "model.safetensors")
    )
    monkeypatch.setattr(
        sizes, "POTION_TOKENIZER_SHA256", sha256_file(potion / "tokenizer.json")
    )
    return reference, potion, write_dataset(tmp_path / "dataset")


def swap_tokens(path: Path, first: str, second: str) -> None:
    data = json.loads(path.read_text())
    vocab = data["model"]["vocab"]
    vocab[first], vocab[second] = vocab[second], vocab[first]
    path.write_text(json.dumps(data))


def test_rows_follow_tokens_not_ids(reference, potion):
    tokens = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "lamp", "dim", "lamps")
    plan = VocabPlan(
        tokens=tokens, source_ids=(None,) * 8, ranks=tuple(range(8)), stats={}
    )
    ref_ids, potion_ids = reference.tokenizer.get_vocab(), potion.tokenizer.get_vocab()
    assert ref_ids["lamp"] != potion_ids["lamp"]

    rows, sources = aligned_rows(plan, reference, potion)

    assert (rows[5] == reference.table[ref_ids["lamp"]]).all()
    assert (rows[6] == potion.table[potion_ids["dim"]]).all()
    pieces = potion.table[[potion_ids["lamp"], potion_ids["##s"]]]
    assert np.allclose(rows[7], pieces.mean(axis=0))
    assert sources[5:] == ("reference", "potion", "pieces")


def test_build_writes_aligned_folders(tiny_inputs, tmp_path):
    summary = build_sizes(*tiny_inputs, tmp_path / "lab", sizes=(SMALL, LARGE))

    for size in (SMALL, LARGE):
        for encoding in ENCODINGS:
            folder = tmp_path / "lab" / variant_name(size, encoding)
            assert load_model(folder).table.shape == (size, 4)
    assert summary[variant_name(SMALL, "f32")]["sources"]["reference"] > 0
    coverage = json.loads((tmp_path / "lab" / "coverage.json").read_text())
    assert {"reference", "potion", f"v{SMALL}", f"v{LARGE}"} == set(coverage["models"])
    built = coverage["models"][f"v{SMALL}"]
    assert set(built["split_word_totals"]) == set(built["split_words"])
    for name, listed in built["split_words"].items():
        assert built["split_word_totals"][name] >= len(listed)
    assert "split_word_totals" not in coverage["models"]["reference"]


def test_int8_folder_holds_decoded_rows(tiny_inputs, tmp_path):
    build_sizes(*tiny_inputs, tmp_path / "lab", sizes=(SMALL,))

    f32 = load_model(tmp_path / "lab" / variant_name(SMALL, "f32")).table
    int8 = load_model(tmp_path / "lab" / variant_name(SMALL, "int8-row")).table
    assert np.array_equal(int8, decode(encode(f32, "int8-row")))


def test_build_is_deterministic(tiny_inputs, tmp_path):
    first = build_sizes(*tiny_inputs, tmp_path / "a", sizes=(SMALL,))
    second = build_sizes(*tiny_inputs, tmp_path / "b", sizes=(SMALL,))

    assert first == second


def test_check_alignment_rejects_moved_special(tiny_inputs, tmp_path):
    build_sizes(*tiny_inputs, tmp_path / "lab", sizes=(SMALL,))
    folder = tmp_path / "lab" / variant_name(SMALL, "f32")
    plan = read_plan(folder / "plan.json")
    swap_tokens(folder / "tokenizer.json", "[CLS]", plan.tokens[5])

    with pytest.raises(ModelError, match="CLS"):
        check_alignment(plan, folder, load_model(folder).table)


def test_check_alignment_rejects_other_rows(tiny_inputs, tmp_path):
    build_sizes(*tiny_inputs, tmp_path / "lab", sizes=(SMALL,))
    folder = tmp_path / "lab" / variant_name(SMALL, "f32")
    rows = load_model(folder).table.copy()
    rows[5] += 1

    with pytest.raises(ModelError, match="row 5"):
        check_alignment(read_plan(folder / "plan.json"), folder, rows)


def test_alignment_texts_are_in_every_fixture(tiny_inputs, tmp_path):
    build_sizes(*tiny_inputs, tmp_path / "lab", sizes=(SMALL,))

    folder = tmp_path / "lab" / variant_name(SMALL, "f32")
    texts = json.loads((folder / "reference.json").read_text())["texts"]
    assert set(ALIGNMENT_TEXTS) <= {t["text"] for t in texts}


@pytest.fixture
def packed_lab(tiny_inputs, tmp_path) -> Path:
    """A built lab whose images come from Python, standing in for `esp-agent-pack`."""
    lab = tmp_path / "lab"
    build_sizes(*tiny_inputs, lab, sizes=(SMALL,))
    rows = load_model(lab / variant_name(SMALL, "f32")).table
    for encoding in ENCODINGS:
        # An INT8 image is packed from the F32 rows, never from the decoded ones.
        image = write_image(V1, encode(rows, encoding), version=2)
        (lab / variant_name(SMALL, encoding) / "packed.bin").write_bytes(image)
    return lab


def test_manifest_checks_every_image(packed_lab):
    manifest = write_manifest(packed_lab)

    assert set(manifest["variants"]) == {variant_name(SMALL, e) for e in ENCODINGS}
    int8 = manifest["variants"][variant_name(SMALL, "int8-row")]
    assert int8["breakdown"]["scales"] == SMALL * 4
    assert int8["sha256"]["packed.bin"] == sha256_file(
        packed_lab / variant_name(SMALL, "int8-row") / "packed.bin"
    )
    assert json.loads((packed_lab / "manifest.json").read_text()) == manifest


def test_manifest_rejects_image_with_other_rows(packed_lab):
    folder = packed_lab / variant_name(SMALL, "int8-row")
    rows = load_model(folder).table * 2
    (folder / "packed.bin").write_bytes(write_image(V1, encode(rows, "int8-row")))

    with pytest.raises(ModelError, match="packed.bin"):
        write_manifest(packed_lab)


METRICS = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")


def against_reference_shortfalls(result: dict, reference: dict, size: int) -> list[str]:
    """`against_reference` on results that carry no per-case outcomes."""

    def bare(scores: dict) -> dict:
        return scores | {"outcomes": {name: {} for name in METRICS}}

    return against_reference(bare(result), bare(reference), size)["shortfalls"]


@pytest.mark.parametrize(
    ("size", "missed"), [(4_000, []), (8_000, []), (16_000, ["hit_at_3"])]
)
def test_each_size_has_its_own_loss_limit(size, missed):
    reference = {"routing_accuracy": 0.20, "hit_at_3": 0.650, "wrong_actions": 10}
    result = {"routing_accuracy": 0.20, "hit_at_3": 0.625, "wrong_actions": 10}

    assert against_reference_shortfalls(result, reference, size) == missed


def test_select_takes_smallest_passing_int8():
    results = {
        "v4k-int8-row": {"against_reference": {"shortfalls": ["hit_at_3"]}},
        "v8k-int8-row": {"against_reference": {"shortfalls": []}},
        "v16k-int8-row": {"against_reference": {"shortfalls": []}},
        "v4k-f32": {"against_reference": {"shortfalls": []}},
    }

    assert select(results, SIZES) == 8_000


def test_select_none_when_nothing_passes():
    results = {
        variant_name(size, "int8-row"): {
            "against_reference": {"shortfalls": ["wrong_actions"]}
        }
        for size in SIZES
    }

    assert select(results, SIZES) is None


def test_score_sizes_reports_subsets_and_precision(
    tiny_inputs, packed_lab, monkeypatch
):
    monkeypatch.setitem(sizes.MAX_LOSS, SMALL, 0.05)  # no real size is this small
    reference_dir, _, dataset = tiny_inputs

    scores = score_sizes(reference_dir, packed_lab, dataset, "validation")

    name = variant_name(SMALL, "int8-row")
    assert "unseen_names" in scores["subsets"][name]
    assert "deltas" in scores["precision"][SMALL]
    assert "selected" in scores
    assert "selected" not in score_sizes(reference_dir, packed_lab, dataset, "test")
