"""Vocabularies of 4,000, 8,000 and 16,000 entries cut from the embedded candidate.

Every size is picked with the settled #88 selection method, filler limited to English
pieces. A token takes its row from the candidate by token string, never by id, because
ids shift when the vocabulary shrinks. Each size is written as an F32 folder and an
INT8 per row folder holding the decoded rows, which score as the stored bytes would.
"""

import json
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from usem_embedded.compact import check_reference
from usem_embedded.coverage import (
    case_subsets,
    count_split_words,
    split_words,
    subset_scores,
    text_coverage,
    text_sets,
)
from usem_embedded.embed import (
    ModelError,
    StaticTable,
    load_model,
    load_tokenizer,
    sha256_file,
)
from usem_embedded.evaluate import Cases, compare, measure, shortfalls
from usem_embedded.export import FIXTURE_TEXTS, export_model, write_json
from usem_embedded.image import breakdown, read_v2
from usem_embedded.pins import (
    PACKER_REPO,
    PACKER_REVISION,
    POTION_MODEL_SHA256,
    POTION_REPO,
    POTION_REVISION,
    POTION_TOKENIZER_SHA256,
    REFERENCE_REPO,
    REFERENCE_REVISION,
    SPLIT_REPO,
    SPLIT_REVISION,
)
from usem_embedded.quantize import Encoded, Encoding, decode, encode
from usem_embedded.split import domain_texts, report_texts
from usem_embedded.vocab import (
    SPECIALS,
    Pieces,
    VocabPlan,
    build_vocab,
    word_counts,
    write_plan,
    write_tokenizer,
)

SIZES = (4_000, 8_000, 16_000)
ENCODINGS: tuple[Encoding, ...] = ("f32", "int8-row")
# The loss allowed on routing and Hit@3, by size: the 250K, 500K and 1M limits.
MAX_LOSS = {4_000: 0.05, 8_000: 0.03, 16_000: 0.02}
# Inputs where a wrong row, a moved special token or a lost continuation would show.
ALIGNMENT_TEXTS = (
    "[PAD] [UNK] [CLS] [SEP] [MASK]",
    "[CLS] set gpio12 high [SEP]",
    "##ing",
    "overheating",
    "°C and µs",
)
SPLIT_WORD_FIXTURES = 20
STATS = ("kept", "new", "dropped", "mandatory", "used_in_train", "filler")
SOURCES = ("reference", "potion", "pieces")


def size_name(size: int) -> str:
    return f"v{size // 1000}k" if size % 1000 == 0 else f"v{size}"


def variant_name(size: int, encoding: Encoding) -> str:
    return f"{size_name(size)}-{encoding}"


def aligned_rows(
    plan: VocabPlan, reference: StaticTable, potion: StaticTable
) -> tuple[np.ndarray, tuple[str, ...]]:
    """The row of every token, found by its string, and where each row came from.

    The candidate's row when it has the token, else Potion's, else (a new word) the
    mean of the Potion rows of its pieces.
    """
    reference_ids = reference.tokenizer.get_vocab()
    potion_ids = potion.tokenizer.get_vocab()
    rows = np.zeros((len(plan.tokens), reference.table.shape[1]), dtype=np.float32)
    sources = []
    for index, token in enumerate(plan.tokens):
        if token in reference_ids:
            rows[index] = reference.table[reference_ids[token]]
            sources.append("reference")
        elif token in potion_ids:
            rows[index] = potion.table[potion_ids[token]]
            sources.append("potion")
        else:
            pieces = [piece.id for piece in potion.tokenizer.model.tokenize(token)]
            rows[index] = potion.table[pieces].mean(axis=0)
            sources.append("pieces")
    return rows, tuple(sources)


def check_alignment(plan: VocabPlan, folder: Path, rows: np.ndarray) -> None:
    """Refuses a folder in which a token id does not select its intended row."""
    data = folder / "tokenizer.json"
    tokenizer = json.loads(data.read_text(encoding="utf-8"))
    vocab = tokenizer["model"]["vocab"]
    count = len(plan.tokens)
    if sorted(vocab.values()) != list(range(count)):
        raise ModelError(f"{data} ids are not exactly 0 to {count - 1}")
    for index, token in enumerate(plan.tokens):
        if vocab.get(token) != index:
            raise ModelError(f"{token!r} has id {vocab.get(token)}, expected {index}")
    if plan.tokens[: len(SPECIALS)] != SPECIALS:
        raise ModelError("the special tokens do not come first in the plan")
    added = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    for index, token in enumerate(SPECIALS):
        if added.get(token) != index:
            raise ModelError(f"{token!r} is not id {index} in added_tokens")
    for token, entry in tokenizer["post_processor"]["special_tokens"].items():
        if entry["ids"] != [vocab[token]]:
            raise ModelError(f"{token!r} has other ids in the post processor")
    table = load_model(folder).table
    if rows.shape != (count, table.shape[1]) or table.shape != rows.shape:
        raise ModelError(f"{folder} has {table.shape} weights, expected {rows.shape}")
    different = np.nonzero((table != rows).any(axis=1))[0]
    if different.size:
        raise ModelError(
            f"{folder} row {different[0]} is not the row of {plan.tokens[different[0]]!r}"
        )


def _unused_rows_changed(
    reference: StaticTable, potion: StaticTable, train: Counter
) -> int:
    """Reference tokens that training never saw but whose row is not Potion's."""
    pieces = Pieces(reference.tokenizer.model)
    used = {piece for word in train for piece in pieces(word)}
    potion_ids = potion.tokenizer.get_vocab()
    return sum(
        token not in used
        and token not in SPECIALS
        and token in potion_ids
        and not np.array_equal(reference.table[index], potion.table[potion_ids[token]])
        for token, index in reference.tokenizer.get_vocab().items()
    )


def _coverage(
    model: StaticTable, reference: StaticTable, sets: dict, words: dict
) -> dict:
    result: dict = {"coverage": {n: text_coverage(model, t) for n, t in sets.items()}}
    if model is not reference:
        result["split_words"] = {
            name: split_words(model, reference, words[name]) for name in words
        }
        result["split_word_totals"] = {
            name: count_split_words(model, reference, words[name]) for name in words
        }
    return result


def build_sizes(
    reference_dir: Path,
    potion_dir: Path,
    dataset: Path,
    out: Path,
    sizes: Sequence[int] = SIZES,
) -> dict:
    """Writes every size as an F32 and an INT8 per row folder, and `coverage.json`."""
    check_reference(reference_dir)
    reference = load_model(reference_dir)
    potion = load_model(potion_dir, POTION_MODEL_SHA256, POTION_TOKENIZER_SHA256)
    if reference.table.shape[1] != potion.table.shape[1]:
        raise ModelError("the reference and Potion have different widths")
    train = domain_texts(dataset)
    unused = _unused_rows_changed(
        reference,
        potion,
        word_counts(reference, [text for texts in train.values() for text in texts]),
    )
    sets = text_sets(dataset, dataset / "authored" / "families.yaml", reference)
    words = {
        name: word_counts(reference, sets[name])
        for name in ("validation", "test", "identifiers", "names")
    }
    out.mkdir(parents=True, exist_ok=True)
    models = {
        "reference": _coverage(reference, reference, sets, words),
        "potion": _coverage(potion, reference, sets, words),
    }
    summary = {}
    for size in sizes:
        plan = build_vocab(
            potion, train, size, report_texts(dataset), english_filler=True
        )
        with tempfile.TemporaryDirectory() as scratch:
            tokenizer_json = Path(scratch) / "tokenizer.json"
            write_tokenizer(plan, potion_dir / "tokenizer.json", tokenizer_json)
            rows, sources = aligned_rows(plan, reference, potion)
            tokenizer, unk_id = load_tokenizer(tokenizer_json)
            built = StaticTable(tokenizer, rows, unk_id)
            lost = split_words(
                built, reference, words["validation"], SPLIT_WORD_FIXTURES
            )
            texts = FIXTURE_TEXTS + ALIGNMENT_TEXTS + tuple(w["word"] for w in lost)
            models[size_name(size)] = _coverage(built, reference, sets, words)
            stats = {key: plan.stats[key] for key in (*STATS, "alphabet")}
            counts = Counter(sources)
            for encoding in ENCODINGS:
                stored = decode(encode(rows, encoding)) if encoding != "f32" else rows
                name = variant_name(size, encoding)
                recipe = {
                    "size": size,
                    "encoding": encoding,
                    "reference_revision": REFERENCE_REVISION,
                    "potion_revision": POTION_REVISION,
                    "split_revision": SPLIT_REVISION,
                    "stats": stats,
                    "sources": {kind: counts[kind] for kind in SOURCES},
                    "unused_rows_changed": unused,
                }
                folder = out / name
                files = export_model(tokenizer_json, stored, recipe, folder, texts)
                write_plan(plan, folder / "plan.json")
                check_alignment(plan, folder, stored)
                summary[name] = recipe | {
                    "sha256": files | {"plan.json": sha256_file(folder / "plan.json")}
                }
    write_json(out / "coverage.json", {"models": models})
    return summary


def check_image(folder: Path) -> tuple[Encoded, bytes]:
    """Checks `packed.bin` against the rest of a model folder.

    An image must have the folder's vocabulary size, width and unknown id, and decode
    to exactly the rows that were scored. A scale rounded differently by the packer
    would otherwise score one table and ship another. Returns the stored table and
    the image bytes.
    """
    model = load_model(folder)
    path = folder / "packed.bin"
    image = path.read_bytes()
    try:
        header, stored = read_v2(image)
    except ValueError as error:
        raise ModelError(f"{path} is not a version 2 or 3 image: {error}") from error
    rows, width = model.table.shape
    shape = (header["vocab_size"], header["dim"], header["unk_id"])
    if shape != (rows, width, model.unk_id):
        raise ModelError(f"{path} does not have the vocabulary and width of {folder}")
    if not np.array_equal(decode(stored), model.table):
        raise ModelError(f"{path} does not decode to the rows scored in {folder}")
    return stored, image


def write_manifest(lab: Path) -> dict:
    """Checks every `packed.bin` against its folder and writes `manifest.json`.

    An image must have the folder's vocabulary size, width, unknown id and encoding, and
    decode to exactly the rows that were scored. A scale rounded differently by the
    packer would otherwise score one table and ship another.
    """
    variants = {}
    folders = sorted(p for p in lab.iterdir() if (p / "model.safetensors").exists())
    for folder in folders:
        stored, image = check_image(folder)
        if not folder.name.endswith(f"-{stored.encoding}"):
            raise ModelError(
                f"{folder / 'packed.bin'} holds {stored.encoding}, not {folder.name}"
            )
        variants[folder.name] = {
            "encoding": stored.encoding,
            "breakdown": breakdown(image),
            "sha256": {
                file.name: sha256_file(file)
                for file in sorted(folder.iterdir())
                if file.is_file()
            },
        }
    manifest = {
        "reference": {"repo": REFERENCE_REPO, "revision": REFERENCE_REVISION},
        "potion": {"repo": POTION_REPO, "revision": POTION_REVISION},
        "split": {"repo": SPLIT_REPO, "revision": SPLIT_REVISION},
        "packer": {"repo": PACKER_REPO, "revision": PACKER_REVISION},
        "variants": variants,
    }
    write_json(lab / "manifest.json", manifest)
    return manifest


def against_reference(result: dict, reference: dict, size: int) -> dict:
    """`compare`, judged by the loss limit of the vocabulary size."""
    return compare(result, reference) | {
        "shortfalls": shortfalls(result, reference, MAX_LOSS[size])
    }


def select(results: dict, sizes: Sequence[int]) -> int | None:
    """The smallest size whose INT8 per row variant misses no limit, if any."""
    for size in sorted(sizes):
        result = results.get(variant_name(size, "int8-row"))
        if result is not None and not result["against_reference"]["shortfalls"]:
            return size
    return None


def score_sizes(reference_dir: Path, lab: Path, dataset: Path, split: str) -> dict:
    """Scores the reference and every variant of `lab` on one split.

    Besides each variant's score against the reference, it holds the scores on the
    held-out subsets and, per size, INT8 per row against F32.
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
        result = measure(load_model(folder), cases)
        results[folder.name] = result | {
            "size": recipe["size"],
            "encoding": recipe["encoding"],
            "against_reference": against_reference(result, control, recipe["size"]),
        }
    scores: dict = {
        "split": split,
        "results": results,
        "subsets": {name: subset_scores(r, subsets) for name, r in results.items()},
        "precision": {
            result["size"]: compare(
                result, results[variant_name(result["size"], "f32")]
            )
            for name, result in results.items()
            if name != "reference" and result["encoding"] == "int8-row"
        },
    }
    if split == "validation":
        scores["selected"] = select(
            results, [r["size"] for r in results.values() if "size" in r]
        )
    return scores
