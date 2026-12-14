# Working on µSEM

Read the [family specification](docs/src/specification.md), published at
<https://usem.veeso.dev/specification.html>, the assigned research issue
and the latest decision in the
[family tracker](https://github.com/veeso/esp-agent/issues/111)
before choosing a model, dataset or experiment. The family targets 500K
and 1M embedding weights. The specification distinguishes proposed
budgets from measurements. Record the evidence before claiming a target passed.

## Where work belongs

- **This GitHub repository** owns the family specification, shared development
  tools, installed skills, submodule pins and µSEM issues. Open new model,
  dataset and experiment issues here, including all `v2` work, which
  [#16](https://github.com/veeso/usem/issues/16) tracks. Each model directory is a Git
  submodule pointing to its own Hugging Face model repository. Never commit
  model files directly to this repository, including through Git LFS.
- **The Hugging Face submodule** owns that model's tokenizer, aligned weights,
  packed image, model-specific recipe, licenses, checksums and model card.
  Commit model changes inside its checkout. Keep reusable tooling shared by
  several models in this workspace.
- **The sibling `../esp-agent` checkout** owns embedded inference, the
  benchmark harness, the supported model catalog and the mdBook. Read its
  own `AGENTS.md` before editing it. The first version's family tracker and
  its earlier research issues stay in `veeso/esp-agent`; qualify references to
  them when writing on GitHub here.

## What esp-agent records

**The esp-agent repository reports released models only.** Its documentation,
model catalog and benchmarks carry facts about released `models/` editions.
Never add experiment specifications, datasets, splits, candidates, results or
research status there. Those stay in this repository and in the Hugging Face
repositories. The local, unpushed `bench` branch may still run candidates.
Research issues receive handoff comments that link back to the evidence, in
whichever repository they live.

## Model folders

Keep production and research artifacts apart:

- **`models/`** holds the µSEM releases, such as `models/usem-500k-en`.
  Their names follow [Model names](#model-names).
- **`datasets/`** holds the release datasets, such as `datasets/usem-corpus-en`.
  Their names follow [Dataset names](#dataset-names).
- **`experiments/`** holds the µSEM Lab family: artifacts made to answer a
  research question, such as converted, quantized or candidate tables.
  Name their Hugging Face repositories and folders `usem-lab-<subject>`, for
  example `experiments/usem-lab-potion-2m-precision`. A Lab model is never
  a release. To ship a result, publish it as a new `models/` edition. A Lab
  dataset is never a release either.

The [README model registry](README.md#hugging-face-model-registry) keeps them
apart too: **Release models** lists only `models/` entries, **Release datasets**
only `datasets/` entries, and **Experimental models** only `experiments/`
entries.

### Release models need a release dataset

**A model MUST NOT be released unless its data is a release dataset.** The data
that selected its vocabulary, trained its rows and produced its published scores
must come from a public `usem-corpus-<language>` dataset, pinned at a tagged
commit. Never publish a model whose README, `NOTICE` or `manifest.json` names a
`usem-lab-*` dataset as its data.

Experiments may use Lab datasets. When a Lab candidate is chosen for release,
publish its dataset first. If the records and splits are identical, checked by
the SHA-256 of every data file, the recorded scores stay valid. If any record or
split differs, train and score the model again on the release dataset.

The procedure is in
[Release a dataset](docs/src/releasing.md#release-a-dataset).

### Model names

A release has an official name and a repository name. Use the official name
in prose, titles and tables, and the repository name only in paths, URLs and
code.

| Where                                                     | Form                     | Example        |
| --------------------------------------------------------- | ------------------------ | -------------- |
| Documents, titles and tables                              | `µSEM-<SIZE>-<language>` | `µSEM-500K-en` |
| Hugging Face, `models/` folders, catalog entries and code | `usem-<size>-<language>` | `usem-500k-en` |

- **Size:** `500k` or `1m`, the rounded number of weights and never bytes. For
  `multilingual` it names the editions whose vocabularies were combined, and
  the card states the real weights.
- **Language:** `en`, `it`, `fr`, `de`, `zh`, `es` or `multilingual`. Write
  English out as `en`.
- **Version:** a Hugging Face tag, `v1`, `v2`. Publish a new tag when the
  vectors or the tokenizer change. Firmware pins the commit.

The full rules are in [docs/src/naming.md](docs/src/naming.md).

### Dataset names

Name a release dataset `usem-corpus-<language>` on Hugging Face and under
`datasets/`, and `µSEM-Corpus-<language>` in prose, titles and tables. The
language codes are those of the models. Never put `splits`, `train`, `test`, a
size or a version in the name. A version is a Hugging Face tag: publish a new tag
when a record or a split changes. Lab datasets are named `usem-lab-<subject>`.

### Model README logo

The README of every model in `models/` MUST show the µSEM logo. Load the image
from `https://usem.veeso.dev/logotype-200.png`, for example with
`![µSEM logo](https://usem.veeso.dev/logotype-200.png)`. Do not copy the image into
the model repository. The website serves the image from
`docs/src/logotype-200.png`; do not replace the URL with a local or third-party
copy.

### Model README content

The README of every model in `models/` follows two rules:

- **Absolute benchmarks.** Show only the model's own scores and measurements,
  for example its test and validation scores and its board measurements. Never
  compare it against C3, Potion or any other model in the README, with columns,
  deltas, intervals or percentages of another model's score. Comparisons belong
  in `evaluation.json` and in the experiment reports.
- **Independent of esp-agent.** A µSEM model works without esp-agent, and
  esp-agent only suggests and uses µSEM models. Usage starts with the download
  and Python, then the standard files for any other runtime. esp-agent appears
  once, as one loader of `packed.bin` on a microcontroller, never as a
  requirement.

## Add or update a model or a dataset

A release dataset follows the same steps, in the `datasets/` folder and the
**Release datasets** tables, with its record count in place of the parameters.

1. Use the actual Hugging Face repository URL and an immutable commit from
   that repository. Use a directory such as `models/usem-500k-en` for the
   English 500K edition, or `experiments/usem-lab-<subject>` for a research
   artifact. Keep private credentials out of the URL in `.gitmodules`.
2. From the workspace root, register a new model with
   `git submodule add <hugging-face-git-url> <model-directory>`, where
   `<model-directory>` includes its `models/` or `experiments/` folder. For an
   existing entry, use `git submodule update --init -- <model-directory>`
   to check out the recorded revision. Fetch model binaries using the storage
   client required by the model repository.
3. Before changing files inside an initialized submodule, check its Git status
   and switch to a working branch. Publish the model commit to its Hugging
   Face repository before recording that revision in this workspace. Other
   contributors must be able to fetch the commit from the registered remote.
4. To pin a published revision, fetch it in the submodule and run
   `git -C <model-directory> checkout --detach <commit>` on a clean checkout.
   Stage the directory in the parent and, for a new submodule, stage
   `.gitmodules`. Review `git diff --cached --submodule=log` and
   `git ls-files --stage -- <model-directory>`. The latter must show one
   entry with mode `160000` and the intended commit. Individual files in
   that listing mean the model was staged incorrectly.
5. Update the [README model registry](README.md#hugging-face-model-registry)
   in the same commit as every submodule addition, pin change, rename or
   removal. Keep one row per model, in the table that matches its folder:
   **Release models** for `models/`, **Experimental models** for
   `experiments/`. Link its Hugging Face repository and
   exact commit, record the parameter count and language, link the local
   submodule path and give the license from the model card. Verify that
   the linked revision equals the staged submodule commit. Remove the
   "No release has been published yet." sentence when adding the first
   release.
6. In the same commit, update the matching table on the website index,
   `docs/src/index.md`. It mirrors the README registry without the
   `Submodule` column. Releasing a model adds a row to the **Release models**
   table in both the README and `docs/src/index.md`, and removes the "No
   release has been published yet." sentence from both and from
   `docs/src/models.md`.

### Document release models

Every release in `models/` has its own section in `docs/src/models.md`, with
the facts listed on that page. Any change to a release, such as a new revision,
a pin change, a rename, a removal or new measurements, updates that section in
the same pull request.

The procedure is in [docs/src/releasing.md](docs/src/releasing.md). Every
release README has these sections, in this order: Purpose, At a glance,
Metrics, Known limits, Usage, How it was made, Files, Versions and License. Its
front matter and logo come first, and the two rules of
[Model README content](#model-readme-content) apply to it.

## Run and hand off an experiment

- Pin the upstream model and tokenizer, data revision and splits, training
  seed, export settings and scoring rules. Keep the aligned tokenizer and
  table together. Record the reproduction command and output checksums.
- Run candidate benchmarks in the local, unpushed `bench` branch of
  `../esp-agent`. Use the repository's `just` recipes. Report held-out
  quality, packed model bytes, firmware bytes, peak RAM and board timings
  against the pinned Potion control. Mark measurements still outstanding.
- Build a passing edition with `just usem_embedded release-build`, publish it on
  Hugging Face, verify its pinned download with `shasum` and
  `just usem_embedded release-check`, then add the accepted revision to
  esp-agent's catalog and benchmarks. Keep model binaries in the model
  repository throughout.
- Before closing an experiment, link its report and measurements in the
  research issue and the family tracker. Give the receiving issue the input
  revision and the question it can now answer.
- Only when a model is released, add its facts to `docs/src/usem/index.md` in
  esp-agent and run `just book` there.

### Write the experiment report

Every experiment must produce a research report in this repository, including
experiments that fail or stop early. Save it as
`docs/src/experiments/yyyy-mm-dd-{slug_of_the_experiment_title}.md`, using the
report date and the lowercase, hyphen-separated experiment title. Add it to the
end of the Experiments section in `docs/src/SUMMARY.md` and to the list in
`docs/src/experiments/index.md`, then check it with `just book`. Reports link
the specification as `../specification.md`.

Use the experiment title as the top-level heading. Follow the
[IMRaD research report format][imrad] with these second-level headings in order.

1. **Abstract** — Summarize the question, approach, main result and conclusion.
2. **Introduction** — Explain the motivation and state the research question
   or hypothesis.
3. **Methods** — Record the pinned inputs, control, reproduction command,
   metrics and acceptance criteria.
4. **Results** — Compare the measurements with the control and acceptance
   criteria. Identify missing measurements and any blocker.
5. **Discussion** — Explain what the evidence supports, what limits the
   conclusion and what decision follows for the next experiment.
6. **References** — Link the sources, research issue and versioned artifacts.

[imrad]: https://writingcenter.gmu.edu/writing-resources/imrad/writing-an-imrad-report

## Tooling

[`uv`](https://docs.astral.sh/uv/) manages Python and the dependencies,
[`dprint`](https://dprint.dev) formats Markdown, Python, TOML and YAML, and
[`just`](https://just.systems) is the command interface. Use a `just` recipe
when one exists; do not bypass it with an ad hoc `uv`, `ruff`, `ty` or `pytest`
command. If a recurring task has no recipe, add a focused one under `just/`.
Run `just` to list every command.

| Command                     | Purpose                                             |
| --------------------------- | --------------------------------------------------- |
| `just setup`                | Install every dependency from the lockfile          |
| `just fmt`                  | Format the files; Python goes through ruff          |
| `just fmt_check`            | Check formatting without changing files             |
| `just lint`                 | Lint the Python code with ruff                      |
| `just lint_fix`             | Apply the safe lint fixes                           |
| `just typecheck`            | Type check the Python code with ty                  |
| `just test`                 | Run the tests; extra arguments go to pytest         |
| `just check`                | Run format check, lint, type check and tests        |
| `just scan_secrets`         | Scan for secrets with TruffleHog                    |
| `just audit_workflows`      | Audit the GitHub Actions workflows with zizmor      |
| `just book`                 | Build the website into `docs/book`                  |
| `just book_serve`           | Serve the website locally and rebuild on changes    |
| `just fetch_model <dir>`    | Check out one model or dataset submodule at its pin |
| `just usem_embedded <args>` | Run the embedded experiment tooling                 |

- Run `just check` before committing. CI runs the same four gates, plus a
  secret scan and a workflow audit.
- CI also builds the website and deploys it from `main` to
  <https://usem.veeso.dev>. The `Website` job is a required check.
- `just book` needs mdBook 0.5.4 and mdbook-mermaid installed locally.
- Add or update dependencies with `uv add`, and commit `uv.lock` with the change.
  Recipes use `--locked`, so they fail when the lockfile is stale.
- Run `just audit_workflows` after any change under `.github/workflows/`. Pin
  actions to a full commit SHA with the version in a comment.
- One test needs the pinned Potion model and is skipped unless `USEM_POTION_DIR`
  points to it.
- When CI job names change, update the required status checks in the `main`
  branch ruleset.

## Installed skills

Read the relevant `SKILL.md` under [`.agents/skills`](.agents/skills) before
using its workflow. Use `hf-cli` for Hub operations, `huggingface-datasets`
for datasets and `train-sentence-transformers` for static embedding training.
The installed collection also includes `huggingface-trackio` for experiment
metrics, `huggingface-papers` for research papers and `trl-training` for
tasks that explicitly use TRL. Select the workflow that fits the issue.

The [lockfile](skills-lock.json) records the source revisions.
`.claude/skills/` contains relative links to the same installed files.
Preserve the lockfile and links together when updating the skills.
The [upstream license](.agents/LICENSE) covers the bundled skill collection.
Original workspace contributions use [Apache-2.0](LICENSE). Preserve
upstream model and dataset license notices in the model repositories.

## Repository conventions

Do all work in this repository on a branch named
`{conventional_commit_scope}/{issue_number}-{issue_title_slug}`. Use the
Conventional Commit scope for the affected area, the issue number without
`#` and the lowercase, hyphen-separated issue title. Reuse the current branch
when it matches. If it is `main` or belongs to another task, ask the
maintainer before creating the branch.

Use Git in the existing checkout. Never use Git worktrees. Keep scratch
files and logs in a system temporary directory created with `mktemp -d`.
Follow the [AI Policy](AI_POLICY.md): never add AI attribution to commits or
pull requests, and fill in the AI disclosure of the pull request template.
Review the staged diff and use Conventional Commits. Obtain the maintainer's
approval before opening a GitHub issue. Open pull requests as drafts unless
the maintainer asks for a ready-for-review PR.
