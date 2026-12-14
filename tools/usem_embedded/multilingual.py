"""Combine the language editions into one model per size, then train and score it.

Every edition lives in the vector space of µSEM-1M-en, so the rows of one token
in several editions can be averaged before the alignment trains them further.
"""

import json
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from typing import Protocol

import numpy as np
from datasets import Dataset, concatenate_datasets

from usem_embedded.align import (
    AlignRecipe,
    align_rows,
    load_multilingual,
    parallel_texts,
)
from usem_embedded.editions import (
    ALIGN_EPOCHS,
    BASELINE_TEXTS_COUNT,
    CONTRASTIVE,
    EDITION_SIZES,
    MAX_LOSS,
    misses,
)
from usem_embedded.embed import (
    ModelError,
    StaticTable,
    embed,
    encode_ids,
    load_model,
    load_tokenizer,
    sha256_file,
)
from usem_embedded.evaluate import (
    Cases,
    RetrievalScore,
    compare,
    hit_at_k_vectors,
    measure,
    paired_bootstrap,
)
from usem_embedded.export import FIXTURE_TEXTS, export_model
from usem_embedded.multilingual_data import LANGUAGES, check_multilingual
from usem_embedded.pins import DIM, EDITION_MODELS, ENGLISH_RELEASES, TRAIN_SEED
from usem_embedded.quantize import decode, encode
from usem_embedded.release import RELEASES
from usem_embedded.sizes import ALIGNMENT_TEXTS
from usem_embedded.train import Recipe, fine_tune, training_data
from usem_embedded.vocab import SPECIALS, VocabPlan, write_tokenizer

__all__ = [
    "choose_run",
    "combined_rows",
    "combined_tokens",
    "cross_language",
    "dedicated_folder",
    "dedicated_model",
    "folder_name",
    "score_multilingual",
    "shared_misses",
    "token_counts",
    "train_multilingual",
]

DATASET_REPO = "veeso/usem-corpus-multilingual"
WIDE = 256
SCALARS = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
ROWS_SENTENCE = (
    "Each row is the mean of the rows of the editions that hold the token, weighted "
    "by how often the training text of each language uses it, then aligned on the "
    "training text of all languages together."
)


class Held(Protocol):
    """The queries and passages of one language, as `evaluate.Cases` holds them."""

    @property
    def queries(self) -> Sequence[dict]: ...

    @property
    def passages(self) -> Sequence[dict]: ...


def combined_tokens(editions: Mapping[str, StaticTable]) -> tuple[str, ...]:
    """The special tokens, then every other token of every edition, sorted."""
    tokens = {
        token for model in editions.values() for token in model.tokenizer.get_vocab()
    }
    return (*SPECIALS, *sorted(tokens - set(SPECIALS)))


def token_counts(model: StaticTable, texts: Iterable[str]) -> Counter[str]:
    """How often each known token of `model` appears in `texts`."""
    counts: Counter[str] = Counter()
    for text in texts:
        for token_id in encode_ids(model, text):
            token = model.tokenizer.id_to_token(token_id)
            if token is not None:
                counts[token] += 1
    return counts


def combined_rows(
    tokens: Sequence[str],
    editions: Mapping[str, StaticTable],
    counts: Mapping[str, Mapping[str, int]],
) -> np.ndarray:
    """One row per token: the mean of the edition rows, weighted by use.

    The weight of an edition is how often its training text uses the token, so an
    edition that never trained the row does not dilute those that did. A token that
    no training text uses takes the plain mean of the editions that hold it.
    """
    width = next(iter(editions.values())).table.shape[1]
    used = np.zeros((len(tokens), width))
    weights = np.zeros(len(tokens))
    plain = np.zeros((len(tokens), width))
    held = np.zeros(len(tokens))
    for code, model in editions.items():
        vocab = model.tokenizer.get_vocab()
        found = [(i, vocab[token]) for i, token in enumerate(tokens) if token in vocab]
        rows = np.array([i for i, _ in found], dtype=int)
        theirs = model.table[[j for _, j in found]].astype(np.float64)
        weight = np.array(
            [counts.get(code, {}).get(tokens[i], 0) for i in rows], dtype=float
        )
        used[rows] += theirs * weight[:, None]
        weights[rows] += weight
        plain[rows] += theirs
        held[rows] += 1
    mean = np.where(
        weights[:, None] > 0,
        used / np.maximum(weights, 1)[:, None],
        plain / np.maximum(held, 1)[:, None],
    )
    return mean.astype(np.float32)


def cross_language(
    model: StaticTable, cases: Mapping[str, Held]
) -> dict[str, RetrievalScore]:
    """Hit@3 of the queries of one language over the passages of another.

    The key is `"<query language>><passage language>"`, for every ordered pair. A
    query whose passages are all missing from the other language is left out and
    never counts as a miss, because the datasets dropped different duplicates.
    """
    if len(cases) < 2:
        return {}
    passage_ids = {
        code: [passage["id"] for passage in subset.passages]
        for code, subset in cases.items()
    }
    id_sets = {code: set(ids) for code, ids in passage_ids.items()}
    pools = {
        code: embed(model, [passage["text"] for passage in subset.passages])
        for code, subset in cases.items()
    }
    found = {}
    for asked, subset in cases.items():
        vectors = embed(model, [query["text"] for query in subset.queries])
        for held, pool in pools.items():
            if asked == held:
                continue
            indices = [
                i
                for i, query in enumerate(subset.queries)
                if id_sets[held].intersection(query["passage_ids"])
            ]
            found[f"{asked}>{held}"] = hit_at_k_vectors(
                [subset.queries[i] for i in indices],
                vectors[indices],
                passage_ids[held],
                pool,
            )
    return found


def shared_misses(
    languages: Mapping[str, Mapping],
    cross: Mapping[str, tuple[float, float]],
    size: str,
) -> list[str]:
    """What a candidate misses of the frozen rule, labelled by language or direction.

    `<language>:reference:<metric>` and `<language>:dedicated:<metric>` come from
    `editions.misses`, with the dedicated edition of the size in place of English.
    `<direction>:reference:hit_at_3` is a cross-language Hit@3 below Potion
    multilingual at 64 values by more than the loss limit of the size.
    """
    found = [
        f"{code}:{label.replace('english:', 'dedicated:')}"
        for code, scores in languages.items()
        for label in misses(
            scores["candidate"], scores["reference_d64"], scores["dedicated"], size
        )
    ]
    found += [
        f"{direction}:reference:hit_at_3"
        for direction, (candidate, reference) in cross.items()
        if reference - candidate > MAX_LOSS[size] + 1e-9
    ]
    return found


def choose_run(runs: Sequence[dict]) -> dict:
    """The run with the fewest misses, then the best mean score, then the first."""

    def key(item: tuple[int, dict]) -> tuple[int, float, int]:
        index, run = item
        mean = (run["routing_accuracy"] + run["hit_at_3"] + run["cross_hit_at_3"]) / 3
        return len(run["shortfalls"]), -mean, index

    return min(enumerate(runs), key=key)[1]


def folder_name(size: str) -> str:
    """The Lab folder of a size, such as `multilingual-1m-d64-int8-row`."""
    return f"multilingual-{size}-d{DIM}-int8-row"


def dedicated_folder(releases: Path, size: str, language: str) -> Path:
    """The checkout of the dedicated edition of a size and language."""
    return releases / f"usem-{size}-{language}"


def dedicated_model(releases: Path, size: str, language: str) -> StaticTable:
    """The dedicated edition, checked against the checksums of its pinned Lab folder."""
    name = f"usem-{size}-{language}"
    release = RELEASES[name]
    expected = release.lab.sha256[release.lab_folder]
    return load_model(
        dedicated_folder(releases, size, language),
        expected["model.safetensors"],
        expected["tokenizer.json"],
    )


def _hit_rates(found: Mapping[str, RetrievalScore]) -> dict[str, float]:
    return {direction: score.hit_rate for direction, score in found.items()}


def _summary(scores: Mapping[str, Mapping], cross: Mapping[str, float]) -> dict:
    """The mean scores of a candidate over the languages and the directions."""

    def mean(name: str) -> float:
        return sum(result[name] for result in scores.values()) / len(scores)

    return {
        "routing_accuracy": mean("routing_accuracy"),
        "hit_at_3": mean("hit_at_3"),
        "wrong_actions": sum(result["wrong_actions"] for result in scores.values()),
        "cross_hit_at_3": sum(cross.values()) / len(cross),
        "languages": {
            code: {name: result[name] for name in SCALARS}
            for code, result in scores.items()
        },
        "cross_language": dict(cross),
    }


def _fixture_texts(dataset: Path) -> tuple[str, ...]:
    baselines = [
        json.loads((dataset / code / "baseline.json").read_text(encoding="utf-8"))
        for code in LANGUAGES
    ]
    return (
        *chain.from_iterable(baselines),
        *FIXTURE_TEXTS[BASELINE_TEXTS_COUNT:],
        *ALIGNMENT_TEXTS,
    )


def _edition_source(size: str, code: str) -> dict:
    repo, revision = (
        ENGLISH_RELEASES[size]
        if code == "en"
        else EDITION_MODELS[f"usem-{size}-{code}"]
    )
    return {"repo": repo, "revision": revision}


def _pairs(dataset: Path, recipe: Recipe) -> Dataset:
    """The contrastive data of every language in one dataset."""
    parts = [training_data(dataset / code, recipe) for code in LANGUAGES]
    if not all(isinstance(part, Dataset) for part in parts):
        raise ModelError("the multilingual recipe needs one dataset of pairs")
    return concatenate_datasets([part for part in parts if isinstance(part, Dataset)])


def train_multilingual(
    dataset: Path,
    releases: Path,
    reference: Path,
    out: Path,
    dataset_revision: str | None = None,
) -> None:
    """Train both sizes of the multilingual model and write the chosen folders.

    The vocabulary of a size is the union of its edition vocabularies, and each row
    starts as `combined_rows`. The rows are aligned on the training text of all the
    languages together, each text aiming at the µSEM-1M-en vector of its English
    original. For each size there are twelve runs: alignment for 20, 30, 45 or 60
    epochs, then no contrastive step or one of one or three epochs. Each is scored on
    validation as decoded INT8 rows, judged with `shared_misses`, and `choose_run`
    chooses. Every run is logged in `out/runs.jsonl`.
    """
    check_multilingual(dataset)
    cases = {code: Cases(dataset / code, "validation") for code in LANGUAGES}
    sides = {code: parallel_texts(dataset / "en", dataset / code) for code in LANGUAGES}
    english = dedicated_model(releases, "1m", "en")
    theirs = [text for code in LANGUAGES for text in sides[code][1]]
    targets = np.vstack([embed(english, sides[code][0]) for code in LANGUAGES])
    wide = load_multilingual(reference, DIM)
    reference_scores = {code: measure(wide, cases[code]) for code in LANGUAGES}
    reference_cross = _hit_rates(cross_language(wide, cases))
    texts = _fixture_texts(dataset)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for size in EDITION_SIZES:
        editions = {code: dedicated_model(releases, size, code) for code in LANGUAGES}
        counts = {
            code: token_counts(editions[code], sides[code][1]) for code in LANGUAGES
        }
        dedicated_scores = {
            code: measure(editions[code], cases[code]) for code in LANGUAGES
        }
        tokens = combined_tokens(editions)
        plan = VocabPlan(tokens, (None,) * len(tokens), tuple(range(len(tokens))), {})
        held = Counter(
            token
            for model in editions.values()
            for token in model.tokenizer.get_vocab()
        )
        with tempfile.TemporaryDirectory() as scratch:
            tokenizer_json = Path(scratch) / "tokenizer.json"
            write_tokenizer(
                plan,
                dedicated_folder(releases, size, "it") / "tokenizer.json",
                tokenizer_json,
            )
            tokenizer, unk_id = load_tokenizer(tokenizer_json)
            start = combined_rows(tokens, editions, counts)
            runs: list[dict] = []
            tables: dict[str, np.ndarray] = {}
            for epochs in ALIGN_EPOCHS:
                align = AlignRecipe(epochs=epochs)
                aligned = align_rows(tokenizer_json, start, theirs, targets, align)
                for contrastive in CONTRASTIVE:
                    rows = aligned
                    if contrastive is not None:
                        data = _pairs(dataset, contrastive)
                        rows = fine_tune(
                            tokenizer_json, aligned, data, contrastive, Path(scratch)
                        )
                    stored = decode(encode(rows, "int8-row"))
                    model = StaticTable(tokenizer, stored, unk_id)
                    scores = {code: measure(model, cases[code]) for code in LANGUAGES}
                    cross = _hit_rates(cross_language(model, cases))
                    name = f"align{epochs}-" + (
                        "none" if contrastive is None else f"c{contrastive.epochs}"
                    )
                    run = {
                        "size": size,
                        "run": name,
                        "alignment": asdict(align),
                        "contrastive": asdict(contrastive) if contrastive else None,
                        **_summary(scores, cross),
                        "shortfalls": shared_misses(
                            {
                                code: {
                                    "candidate": scores[code],
                                    "reference_d64": reference_scores[code],
                                    "dedicated": dedicated_scores[code],
                                }
                                for code in LANGUAGES
                            },
                            {d: (cross[d], reference_cross[d]) for d in cross},
                            size,
                        ),
                    }
                    runs.append(run)
                    tables[name] = stored
                    lines.append(json.dumps(run, ensure_ascii=False, sort_keys=True))
            chosen = choose_run(runs)
            record = {
                "size": size,
                "chosen": chosen,
                "seed": TRAIN_SEED,
                "vocabulary": {
                    "entries": len(tokens),
                    "used_in_train": len(set().union(*counts.values())),
                    "shared_by": {
                        str(n): sum(held[token] == n for token in tokens)
                        for n in range(1, len(LANGUAGES) + 1)
                    },
                },
                "rows": ROWS_SENTENCE,
                "sources": {
                    "editions": {
                        code: _edition_source(size, code) for code in LANGUAGES
                    },
                    "alignment_target": dict(
                        zip(("repo", "revision"), ENGLISH_RELEASES["1m"], strict=True)
                    ),
                    "dataset": {
                        "repo": DATASET_REPO,
                        "revision": dataset_revision,
                        "manifest_sha256": sha256_file(dataset / "manifest.json"),
                    },
                },
            }
            export_model(
                tokenizer_json,
                tables[chosen["run"]],
                record,
                out / folder_name(size),
                texts,
            )
    (out / "runs.jsonl").write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8"
    )


def _compared(candidate: dict, control: dict) -> dict:
    """`compare` without its shortfalls, which use another limit."""
    return {k: v for k, v in compare(candidate, control).items() if k != "shortfalls"}


def _points(candidate: RetrievalScore, control: RetrievalScore) -> dict:
    ids = sorted(candidate.outcomes)
    if not ids:
        return {}
    difference, low, high = paired_bootstrap(
        [candidate.outcomes[i] for i in ids], [control.outcomes[i] for i in ids]
    )
    return {
        "points": round(100 * difference, 2),
        "low": round(100 * low, 2),
        "high": round(100 * high, 2),
    }


def score_multilingual(
    dataset: Path, releases: Path, reference: Path, lab: Path, split: str
) -> dict:
    """Score both sizes on one split, in every language and across languages."""
    check_multilingual(dataset)
    cases = {code: Cases(dataset / code, split) for code in LANGUAGES}
    wide = load_multilingual(reference, WIDE)
    narrow = StaticTable(wide.tokenizer, wide.table[:, :DIM], wide.unk_id)
    models = {DIM: narrow, WIDE: wide}
    controls = {
        dim: {code: measure(model, cases[code]) for code in LANGUAGES}
        for dim, model in models.items()
    }
    controls_cross = {
        dim: cross_language(model, cases) for dim, model in models.items()
    }
    sizes = {}
    for size in EDITION_SIZES:
        candidate = load_model(lab / folder_name(size))
        scores = {code: measure(candidate, cases[code]) for code in LANGUAGES}
        dedicated = {
            code: measure(dedicated_model(releases, size, code), cases[code])
            for code in LANGUAGES
        }
        found = cross_language(candidate, cases)
        languages = {
            code: {
                "candidate": scores[code],
                "reference_d64": controls[DIM][code],
                "reference_d256": controls[WIDE][code],
                "dedicated": dedicated[code],
                "against_reference_d64": _compared(scores[code], controls[DIM][code]),
                "against_dedicated": _compared(scores[code], dedicated[code]),
            }
            for code in LANGUAGES
        }
        cross = {}
        rates: dict[str, tuple[float, float]] = {}
        for direction, result in found.items():
            asked, held = direction.split(">")
            cross[direction] = {
                "query_language": asked,
                "passage_language": held,
                "cases": len(result.outcomes),
                "candidate": result.hit_rate,
                "reference_d64": controls_cross[DIM][direction].hit_rate,
                "reference_d256": controls_cross[WIDE][direction].hit_rate,
                "against_reference_d64": _points(
                    result, controls_cross[DIM][direction]
                ),
            }
            rates[direction] = (
                result.hit_rate,
                controls_cross[DIM][direction].hit_rate,
            )
        sizes[size] = {
            "languages": languages,
            "cross_language": cross,
            "misses": shared_misses(languages, rates, size),
        }
    return {"split": split, "language": "multilingual", "sizes": sizes}
