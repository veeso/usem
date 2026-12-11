"""Narrower and lower-precision variants of the reference model, built and scored.

A variant folder holds the dequantized F32 table, which scores exactly as the
stored precision would, and `packed.bin` with the real low-precision bytes.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from usem_embedded.embed import (
    ModelError,
    StaticTable,
    embed,
    load_model,
    sha256_file,
)
from usem_embedded.evaluate import Cases, compare, measure, shortfalls
from usem_embedded.export import export_model, write_json
from usem_embedded.image import breakdown, read_v1, write_image
from usem_embedded.pins import (
    REFERENCE_FOLDER,
    REFERENCE_REPO,
    REFERENCE_REVISION,
    REFERENCE_SHA256,
    TRAIN_SEED,
)
from usem_embedded.quantize import ENCODINGS, Encoding, decode, encode
from usem_embedded.reduce import reduce_rows

WIDTHS = (64, 32, 16)
# The loss allowed on routing and Hit@3, by width: the 1M, 500K and 250K limits.
MAX_LOSS = {64: 0.02, 32: 0.03, 16: 0.05}
# The reference's S3 firmware image and packed model, measured by the #88 experiment.
REFERENCE_FIRMWARE_BYTES = 4_561_888
REFERENCE_PACKED_BYTES = 4_340_136


def variant_name(width: int, encoding: Encoding) -> str:
    return f"d{width}-{encoding}"


def check_reference(folder: Path) -> None:
    """Refuses a folder that is not the pinned reference model."""
    for name, expected in REFERENCE_SHA256.items():
        if sha256_file(folder / name) != expected:
            raise ModelError(f"checksum mismatch for {folder / name}")


def _vector_error(table: np.ndarray, decoded: np.ndarray) -> dict[str, float]:
    exact, stored = table.astype(np.float64), decoded.astype(np.float64)
    error = stored - exact
    norms = np.linalg.norm(exact, axis=1) * np.linalg.norm(stored, axis=1)
    cosines = np.divide(
        (exact * stored).sum(axis=1),
        norms,
        out=np.zeros(len(exact)),
        where=norms > 0,
    )
    cosines[~exact.any(axis=1) & ~stored.any(axis=1)] = 1
    return {
        "max_abs": float(np.abs(error).max()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "rel_frobenius": float(np.linalg.norm(error) / np.linalg.norm(exact)),
        "mean_row_cosine": float(cosines.mean()),
        "min_row_cosine": float(cosines.min()),
    }


def build_variants(reference: Path, out: Path, widths: Sequence[int] = WIDTHS) -> dict:
    """Writes every variant folder and `manifest.json`, which it returns."""
    table = load_model(reference).table
    v1 = read_v1((reference / "model.bin").read_bytes())
    variants = {}
    for width in widths:
        rows = reduce_rows(table, width)
        for encoding in ENCODINGS:
            if width == table.shape[1] and encoding == "f32":
                continue  # the reference itself
            name = variant_name(width, encoding)
            encoded = encode(rows, encoding)
            decoded = decode(encoded)
            recipe = {
                "width": width,
                "encoding": encoding,
                "pca": None
                if width == table.shape[1]
                else {
                    "svd_solver": "full",
                    "random_state": TRAIN_SEED,
                    "centered": True,
                },
                "reference_revision": REFERENCE_REVISION,
                "vector_error": _vector_error(rows, decoded),
            }
            folder = out / name
            files = export_model(reference / "tokenizer.json", decoded, recipe, folder)
            image = write_image(v1, encoded)
            (folder / "packed.bin").write_bytes(image)
            variants[name] = {
                "width": width,
                "encoding": encoding,
                "breakdown": breakdown(image),
                "firmware_estimate": REFERENCE_FIRMWARE_BYTES
                - REFERENCE_PACKED_BYTES
                + len(image),
                "sha256": files | {"packed.bin": sha256_file(folder / "packed.bin")},
            }
    manifest = {
        "reference": {
            "repo": REFERENCE_REPO,
            "revision": REFERENCE_REVISION,
            "folder": REFERENCE_FOLDER,
            "sha256": {
                name: sha256_file(reference / name) for name in REFERENCE_SHA256
            },
        },
        "variants": variants,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def _neighbors(model: StaticTable, texts: Sequence[str], k: int) -> np.ndarray:
    vectors = embed(model, texts)
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    return np.argsort(-similarities, axis=1, kind="stable")[:, :k]


def neighbor_recall(
    reference: StaticTable, variant: StaticTable, texts: Sequence[str], k: int = 10
) -> float:
    """The share of each text's `k` nearest texts that the variant keeps."""
    k = min(k, len(texts) - 1)
    pairs = zip(
        _neighbors(reference, texts, k).tolist(),
        _neighbors(variant, texts, k).tolist(),
        strict=True,
    )
    return float(np.mean([len(set(a) & set(b)) / k for a, b in pairs]))


def against_reference(result: dict, reference: dict, width: int) -> dict:
    """`compare`, judged by the loss limit of the variant's width."""
    return compare(result, reference) | {
        "shortfalls": shortfalls(result, reference, MAX_LOSS[width])
    }


def select(results: dict, sizes: dict[str, int]) -> dict[int, str | None]:
    """Per width, the smallest variant that misses no limit, if any does not."""
    selected: dict[int, str | None] = {}
    passing = sorted(
        (sizes[name], name, result["width"])
        for name, result in results.items()
        if "against_reference" in result  # the reference is not a candidate
        and not result["against_reference"]["shortfalls"]
    )
    for name, result in results.items():
        if "against_reference" in result:
            selected[result["width"]] = None
    for _, name, width in reversed(passing):
        selected[width] = name
    return selected


def score_variants(reference: Path, lab: Path, dataset: Path, split: str) -> dict:
    """Scores the reference and every variant of `lab` on one split."""
    manifest = json.loads((lab / "manifest.json").read_text(encoding="utf-8"))
    cases = Cases(dataset, split)
    texts = [record["text"] for record in (*cases.queries, *cases.passages)]
    model = load_model(reference)
    control = measure(model, cases)
    width = model.table.shape[1]
    results = {variant_name(width, "f32"): control | {"width": width}}
    for name, variant in manifest["variants"].items():
        candidate = load_model(lab / name)
        result = measure(candidate, cases)
        results[name] = result | {
            "width": variant["width"],
            "against_reference": against_reference(result, control, variant["width"]),
            "neighbor_recall": neighbor_recall(model, candidate, texts),
        }
    scores: dict = {"split": split, "results": results}
    if split == "validation":
        sizes = {
            name: variant["breakdown"]["total"]
            for name, variant in manifest["variants"].items()
        }
        scores["selected"] = select(results, sizes)
    return scores
