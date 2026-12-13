# Contributing to µSEM

Thank you for helping. Please read the [Code of Conduct](CODE_OF_CONDUCT.md)
and the [AI Policy](AI_POLICY.md) before you start.

## Before you start

- Read the [family specification](docs/src/specification.md) and the
  [family tracker](https://github.com/veeso/esp-agent/issues/111).
- Open an issue before a large change, so we can agree on it first.
- Open µSEM issues in [this repository](https://github.com/veeso/usem/issues).
  The second version of the models is tracked in
  [#16](https://github.com/veeso/usem/issues/16).
- Earlier research issues stay in
  [esp-agent](https://github.com/veeso/esp-agent/issues).

## Set up

Install these tools:

- [uv](https://docs.astral.sh/uv/), which installs Python and the dependencies
- [just](https://just.systems), which runs the project commands
- [dprint](https://dprint.dev), which formats the files

[TruffleHog](https://github.com/trufflesecurity/trufflehog) and
[zizmor](https://docs.zizmor.sh) are optional. CI runs both for you.

Then install the dependencies:

```sh
just setup
```

## Check your change

Run `just` to list every command. Before you open a pull request, run:

```sh
just check
```

It runs these checks, which CI also runs:

| Command          | What it does                |
| ---------------- | --------------------------- |
| `just fmt_check` | Checks the file formatting  |
| `just lint`      | Lints the Python code       |
| `just typecheck` | Type checks the Python code |
| `just test`      | Runs the tests              |

Use `just fmt` to format files and `just lint_fix` to apply safe lint fixes.

## Models and experiments

Model files never go into this repository. Each model lives in its own Hugging
Face repository and is added here as a Git submodule. Every experiment needs a
report under `docs/src/experiments/`, even when it fails.
[AGENTS.md](AGENTS.md) describes both workflows in detail.

## Pull requests

- Work on a branch named `{scope}/{issue_number}-{issue_title_slug}`.
- Use [Conventional Commits](https://www.conventionalcommits.org).
- Fill in the pull request template, including the AI disclosure.

## License

Your contributions are released under the [Apache License 2.0](LICENSE).
