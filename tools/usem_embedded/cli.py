"""The `usem-embedded` command line."""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import numpy as np

from usem_embedded.compact import build_variants, check_reference, score_variants
from usem_embedded.distill import distill_rows
from usem_embedded.edition_cli import add_commands
from usem_embedded.embed import ModelError, load_model, sha256_file
from usem_embedded.evaluate import (
    Cases,
    best_run,
    measure,
    objective,
    score,
    shortfalls,
)
from usem_embedded.export import export_model, write_json
from usem_embedded.init import transfer_rows
from usem_embedded.multilingual_cli import add_commands as add_multilingual_commands
from usem_embedded.pins import (
    EDITION_SCORE_SHA256,
    POTION_MODEL_SHA256,
    POTION_REPO,
    POTION_REVISION,
    POTION_TOKENIZER_SHA256,
    TEACHER_REPO,
    TEACHER_REVISION,
)
from usem_embedded.release import (
    build_release,
    check_release,
    edition_evidence,
    evidence,
)
from usem_embedded.retrain import (
    check_inputs,
    decide,
    git_head,
    score_retrain,
    write_retrain_manifest,
)
from usem_embedded.retrain import sweep as retrain_sweep
from usem_embedded.shapes import (
    BUDGET_RULE,
    REPRESENTATIVE_RULE,
    build_candidates,
    confirm,
    judge_board,
    representatives,
    score_shapes,
    select_shapes,
)
from usem_embedded.sizes import build_sizes, score_sizes, write_manifest
from usem_embedded.sources import SOURCES, fetch, write_lock
from usem_embedded.split import build_dataset, domain_texts, report_texts
from usem_embedded.train import (
    NegativeMode,
    Recipe,
    fine_tune,
    training_data,
    training_pairs,
)
from usem_embedded.vocab import build_vocab, read_plan, write_plan, write_tokenizer


def run_fetch(args: argparse.Namespace) -> None:
    for source in SOURCES:
        print(f"fetching {source.name}", flush=True)
        fetch(source, args.out)
    lock = args.lock or args.out / "sources.lock.json"
    lock.parent.mkdir(parents=True, exist_ok=True)
    write_lock(SOURCES, lock)


def run_build(args: argparse.Namespace) -> None:
    manifest = build_dataset(args.sources, args.authored, args.out)
    print(json.dumps(manifest, indent=1, sort_keys=True))


def run_vocab(args: argparse.Namespace) -> None:
    potion = load_model(args.potion, POTION_MODEL_SHA256, POTION_TOKENIZER_SHA256)
    plan = build_vocab(
        potion, domain_texts(args.dataset), report_texts=report_texts(args.dataset)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_tokenizer(plan, args.potion / "tokenizer.json", args.out / "tokenizer.json")
    write_plan(plan, args.out / "plan.json")
    print(json.dumps(plan.stats, indent=1))


def run_rows(args: argparse.Namespace) -> None:
    potion = load_model(args.potion, POTION_MODEL_SHA256, POTION_TOKENIZER_SHA256)
    plan = read_plan(args.vocab / "plan.json")
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "transferred.npy", transfer_rows(plan, potion))
    np.save(
        args.out / "distilled.npy", distill_rows(plan, TEACHER_REPO, TEACHER_REVISION)
    )


def run_train(args: argparse.Namespace) -> None:
    recipe = Recipe(lr=args.lr, epochs=args.epochs, negatives=args.negatives)
    data = training_data(args.dataset, recipe)
    rows = fine_tune(args.tokenizer, np.load(args.rows), data, recipe, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "rows.npy", rows)


# Candidate folders: which tokenizer and starting rows each one fine-tunes.
CANDIDATES = {
    "c1-potion-adapted": ("potion", True),
    "c2-embedded-unadapted": ("transferred", False),
    "c3-embedded-adapted": ("transferred", True),
    "c4-embedded-student": ("distilled", True),
}
GRID = [(lr, epochs) for lr in (0.01, 0.05) for epochs in (1, 2, 3)]


def potion_dir(path: Path | None) -> Path:
    if path:
        return path
    from huggingface_hub import snapshot_download

    files = ["model.safetensors", "tokenizer.json"]
    return Path(
        snapshot_download(POTION_REPO, revision=POTION_REVISION, allow_patterns=files)
    )


def run_sweep(args: argparse.Namespace) -> None:
    folder = potion_dir(args.potion)
    potion = load_model(folder, POTION_MODEL_SHA256, POTION_TOKENIZER_SHA256)
    cases = Cases(args.dataset, "validation")
    control = measure(potion, cases)
    pairs = training_pairs(args.dataset)
    lab = args.lab or args.out.parent / "lab"
    log = args.out.parent / "runs.jsonl"
    log.unlink(missing_ok=True)

    def record(entry: dict) -> None:
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, sort_keys=True) + "\n")
        print(json.dumps(entry, sort_keys=True), flush=True)

    def summary(name: str, result: dict, **extra) -> dict:
        keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
        entry = {"candidate": name} | {key: result[key] for key in keys} | extra
        return entry | {
            "objective": objective(entry),
            "shortfalls": shortfalls(entry, control),
        }

    record(summary("c0-potion-base-2M", control))
    for name, (start, trains) in CANDIDATES.items():
        if start == "potion":
            tokenizer, rows = folder / "tokenizer.json", potion.table
        else:
            tokenizer, rows = (
                args.vocab / "tokenizer.json",
                np.load(args.rows / f"{start}.npy"),
            )
        runs = []
        for lr, epochs in GRID if trains else [(None, 0)]:
            recipe = Recipe(lr=lr, epochs=epochs) if lr is not None else None
            out = args.out / f"{name}-lr{lr}-e{epochs}"
            trained = fine_tune(tokenizer, rows, pairs, recipe, out) if recipe else rows
            exported = export_model(tokenizer, trained, {"candidate": name}, out)
            result = measure(load_model(out), cases)
            entry = summary(name, result, lr=lr, epochs=epochs, sha256=exported)
            record(entry)
            runs.append(entry | {"rows": trained, "recipe": recipe})
        chosen = best_run(runs)
        details = {
            "candidate": name,
            "rows": start,
            "recipe": asdict(chosen["recipe"]) if chosen["recipe"] else None,
            "potion_revision": POTION_REVISION,
            "teacher_revision": TEACHER_REVISION if start == "distilled" else None,
        }
        export_model(tokenizer, chosen["rows"], details, lab / name)


def run_score(args: argparse.Namespace) -> None:
    folder = potion_dir(args.potion)
    control = score(folder, args.dataset, args.split)
    results = {"c0-potion-base-2M": control}
    for name in CANDIDATES:
        results[name] = score(args.lab / name, args.dataset, args.split, control)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, results)
    for name, result in results.items():
        keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
        against = result.get("against_control", {})
        print(name, {k: result[k] for k in keys}, against.get("shortfalls"))


def run_compact(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    manifest = build_variants(args.reference, args.out)
    for name, variant in manifest["variants"].items():
        print(name, variant["breakdown"], variant["firmware_estimate"])


def run_score_compact(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    scores = score_variants(args.reference, args.lab, args.dataset, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    for name, result in scores["results"].items():
        keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
        against = result.get("against_reference", {})
        print(name, {k: result[k] for k in keys}, against.get("shortfalls"))
    if "selected" in scores:
        print("selected", scores["selected"])


def run_vocab_sizes(args: argparse.Namespace) -> None:
    summary = build_sizes(
        args.reference, potion_dir(args.potion), args.dataset, args.out
    )
    for name, variant in summary.items():
        print(
            name, variant["stats"], variant["sources"], variant["unused_rows_changed"]
        )


def run_vocab_manifest(args: argparse.Namespace) -> None:
    manifest = write_manifest(args.lab)
    for name, variant in manifest["variants"].items():
        print(name, variant["breakdown"])


def run_score_vocab_sizes(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    scores = score_sizes(args.reference, args.lab, args.dataset, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    for name, result in scores["results"].items():
        keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
        against = result.get("against_reference", {})
        print(name, {k: result[k] for k in keys}, against.get("shortfalls"))
    if "selected" in scores:
        print("selected", scores["selected"])


def run_release_build(args: argparse.Namespace) -> None:
    language = args.repository.rpartition("-")[2]
    edition = language != "en"
    if edition == (args.potion_scores is not None):
        raise SystemExit(
            "--potion-scores is for the English releases only, and they need it"
        )
    splits = {}
    for split in ("validation", "test"):
        if edition:
            path = args.lab / "scores" / f"{language}-{split}.json"
            if sha256_file(path) != EDITION_SCORE_SHA256.get(path.name):
                raise ModelError(f"checksum mismatch for {path}")
            recorded = read_json(path)
            if recorded.get("split") != split:
                raise ModelError(f"{path} does not contain {split} scores")
            splits[split] = edition_evidence(args.repository, recorded)
        else:
            splits[split] = evidence(
                args.repository,
                read_json(args.potion_scores / f"{split}.json"),
                read_json(args.lab / "scores" / f"{split}.json"),
            )
    manifest = build_release(args.repository, args.lab, args.out)
    write_json(args.out / "evaluation.json", splits)
    print(manifest["name"], manifest["breakdown"]["total"], "bytes")
    for split, result in splits.items():
        missed = result["misses"] if edition else result["against_potion"]["shortfalls"]
        print(split, "missed:", missed)


def run_release_check(args: argparse.Namespace) -> None:
    print(f"largest fixture difference {check_release(args.folder):.3g}")


def run_retrain_sweep(args: argparse.Namespace) -> None:
    selection = retrain_sweep(args.reference, args.vocab_lab, args.dataset, args.out)
    print("selected", json.dumps(selection["recipe"], sort_keys=True))


def run_retrain_manifest(args: argparse.Namespace) -> None:
    manifest = write_retrain_manifest(args.lab)
    for name, variant in manifest["variants"].items():
        print(name, variant["breakdown"])


def run_score_retrain(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    scores = score_retrain(args.reference, args.lab, args.dataset, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    for name, result in scores["results"].items():
        keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
        against = result.get("against_reference", {})
        print(name, {k: result[k] for k in keys}, against.get("shortfalls"))
    if "validation_verdict" in scores:
        print("validation_verdict", scores["validation_verdict"])


def run_retrain_decide(args: argparse.Namespace) -> None:
    decision = decide(
        json.loads(args.validation.read_text(encoding="utf-8")),
        json.loads(args.test.read_text(encoding="utf-8")),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, decision)
    print(json.dumps(decision, indent=1, sort_keys=True))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    print(json.dumps(result, indent=1, sort_keys=True))


def run_shapes_build(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    check_inputs(args.vocab_lab)
    args.out.mkdir(parents=True, exist_ok=True)
    build_candidates(args.vocab_lab, args.dataset, args.out)


def run_shapes_score(args: argparse.Namespace) -> None:
    check_reference(args.reference)
    scores = score_shapes(args.reference, args.lab, args.dataset, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, scores)
    keys = ("routing_accuracy", "wrong_actions", "hit_at_3", "general_hit_at_3")
    for name, result in scores["results"].items():
        against = result.get("against_reference", {})
        print(name, {k: result[k] for k in keys}, against.get("shortfalls"))


def run_shapes_representatives(args: argparse.Namespace) -> None:
    write_result(args.out, representatives(read_json(args.validation)))


def run_shapes_select(args: argparse.Namespace) -> None:
    runs = read_json(args.board)["runs"]
    sizes = {
        name: variant["breakdown"]["total"]
        for name, variant in read_json(args.manifest)["variants"].items()
    }
    selection = select_shapes(read_json(args.validation), runs, sizes)
    selection |= {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "rules": {"representative": REPRESENTATIVE_RULE, "budget": BUDGET_RULE},
        "board": judge_board(runs),
    }
    write_result(args.out, selection)


def run_shapes_confirm(args: argparse.Namespace) -> None:
    write_result(args.out, confirm(read_json(args.selection), read_json(args.test)))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="usem-embedded")
    commands = root.add_subparsers(required=True)

    command = commands.add_parser("fetch", help="fetch and verify the pinned sources")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--lock", type=Path)
    command.set_defaults(run=run_fetch)

    command = commands.add_parser("build", help="build the grouped split")
    command.add_argument("--sources", type=Path, required=True)
    command.add_argument("--authored", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_build)

    command = commands.add_parser("vocab", help="select the embedded vocabulary")
    command.add_argument("--potion", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_vocab)

    command = commands.add_parser(
        "rows", help="write the transferred and distilled rows"
    )
    command.add_argument("--potion", type=Path, required=True)
    command.add_argument("--vocab", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_rows)

    command = commands.add_parser("train", help="fine-tune rows with one recipe")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--tokenizer", type=Path, required=True)
    command.add_argument("--rows", type=Path, required=True)
    command.add_argument("--lr", type=float, required=True)
    command.add_argument("--epochs", type=int, required=True)
    command.add_argument("--negatives", choices=get_args(NegativeMode), default="none")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_train)

    command = commands.add_parser("sweep", help="train the recipe grid on validation")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--vocab", type=Path, required=True)
    command.add_argument("--rows", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--potion", type=Path)
    command.add_argument("--lab", type=Path)
    command.set_defaults(run=run_sweep)

    command = commands.add_parser("score", help="score C0 to C4 on one split")
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--potion", type=Path)
    command.set_defaults(run=run_score)

    command = commands.add_parser(
        "compact", help="build the narrower and lower-precision variants"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_compact)

    command = commands.add_parser(
        "score-compact", help="score the variants against the reference"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_score_compact)

    command = commands.add_parser(
        "vocab-sizes", help="build the 4k, 8k and 16k vocabularies from the reference"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--potion", type=Path)
    command.set_defaults(run=run_vocab_sizes)

    command = commands.add_parser(
        "vocab-manifest", help="check the packed images and write the manifest"
    )
    command.add_argument("--lab", type=Path, required=True)
    command.set_defaults(run=run_vocab_manifest)

    command = commands.add_parser(
        "score-vocab-sizes", help="score the vocabulary sizes against the reference"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_score_vocab_sizes)

    command = commands.add_parser(
        "release-build", help="build a release folder and its evidence from a Lab"
    )
    command.add_argument("--repository", required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--potion-scores", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_release_build)

    command = commands.add_parser(
        "release-check", help="check a release folder against its checksums"
    )
    command.add_argument("--folder", type=Path, required=True)
    command.set_defaults(run=run_release_check)

    command = commands.add_parser(
        "retrain-sweep", help="train the #117 recipe grid on validation and export"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--vocab-lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_retrain_sweep)

    command = commands.add_parser(
        "retrain-manifest", help="check the packed images and write the manifest"
    )
    command.add_argument("--lab", type=Path, required=True)
    command.set_defaults(run=run_retrain_manifest)

    command = commands.add_parser(
        "score-retrain", help="score the retrained shapes against the reference"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_score_retrain)

    command = commands.add_parser(
        "retrain-decide", help="apply the stop rule to the validation and test scores"
    )
    command.add_argument("--validation", type=Path, required=True)
    command.add_argument("--test", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_retrain_decide)

    command = commands.add_parser(
        "shapes-build", help="train and export the candidates of the family shapes"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--vocab-lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_shapes_build)

    command = commands.add_parser(
        "shapes-score", help="score the candidates against the reference"
    )
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--lab", type=Path, required=True)
    command.add_argument("--dataset", type=Path, required=True)
    command.add_argument("--split", choices=("validation", "test"), required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_shapes_score)

    command = commands.add_parser(
        "shapes-representatives", help="pick one candidate per shape on validation"
    )
    command.add_argument("--validation", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_shapes_representatives)

    command = commands.add_parser(
        "shapes-select", help="choose a shape for each budget from the board runs"
    )
    command.add_argument("--validation", type=Path, required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--board", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_shapes_select)

    command = commands.add_parser(
        "shapes-confirm", help="add the test shortfalls to the selection"
    )
    command.add_argument("--selection", type=Path, required=True)
    command.add_argument("--test", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=run_shapes_confirm)

    add_commands(commands)
    add_multilingual_commands(commands)

    return root


def main() -> None:
    args = parser().parse_args()
    args.run(args)
