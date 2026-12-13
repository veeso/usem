# Release a model or a dataset

A release is a model or a dataset that other people can download, verify and
rely on. Follow the steps of each procedure in order. Every step has a command or
a file to check, and a release is not done until the last step is.

Use the names of [Model and dataset names](naming.md): the official name in prose
and the repository name in paths and code.

## A model needs a release dataset

**A model can be released only with a release dataset.** The data that selected
its vocabulary, trained its rows and produced its published scores must come from
a public `usem-corpus-<language>` dataset, pinned at a tagged commit. A research
dataset, named `usem-lab-<subject>`, is not enough.

An experiment may use a research dataset. Before its result is released, publish
that data as a release dataset:

- If every data file has the same SHA-256, the recorded scores stay valid and the
  model is not trained again.
- If any record, label or split differs, train and score the model again on the
  release dataset.

## Release a dataset

1. **Check the rights.** Every source must allow redistribution. Pin the commit
   and the checksum of each one in `sources.lock.json`, and put its license text
   in `LICENSES/`. Each record names its source and license.
2. **Check the splits.** Records are grouped by command family and source
   document before they are split, so that no group is in two splits.
   Translations of one source stay in the same split.
3. **Review it.** The maintainer approves the `test` split. The card says which
   splits were reviewed, by whom and when, which were not, and which text a
   language model wrote.
4. **Name it.** Choose `usem-corpus-<language>`.
5. **Write the checksums.** `manifest.json` holds the SHA-256 of every file in
   `data/`, the split salt and the record counts.
6. **Upload privately.** Upload the files and the card to a private Hugging Face
   dataset, and record the commit. To promote a research dataset without changing
   its data, rename its repository instead, which keeps its commits. It is already
   public, so steps 8 and 9 apply before the rename.
7. **Download the pinned commit.** Download it into a new folder and compare every
   file in `data/` with `manifest.json`.
8. **Write the card.** Use the sections below.
9. **Ask the maintainer.** Show the rendered card, the sources, the licenses and
   the review status, and wait for approval.
10. **Publish.** Make the repository public and tag the approved commit `v1`.
    Never move a tag.
11. **Check as a stranger.** Download the tag without a token and compare the
    checksums again.
12. **Register in this repository.** Add the submodule under `datasets/`, pinned
    to the tagged commit, and update the registry in `README.md` and
    `docs/src/index.md`.

### Dataset card sections

The front matter has `license`, `language`, `pretty_name` and `task_categories`.
The title is the official name, and these sections follow in this order:

1. **Purpose.** What the dataset is for, what it is not for and the areas it
   covers.
2. **Sources.** Every source with its version, content and license.
3. **Changes to the source text.** What was removed, cut or relabelled.
4. **Splits.** How records are grouped and the counts of each split.
5. **Authorship and review.** Who or what wrote the authored text, and the review
   status of each split.
6. **Scoring.** The rules behind the scores that the model READMEs report.
7. **Files and reproduction**, **Versions** and **License**.

## Release a model

This is the procedure that published [µSEM-500K-en and µSEM-1M-en](models.md).

1. **Pick a candidate.** Take the Lab folder that a research report chose, with
   its size-matched control. Its scores and its `SHA256SUMS` must already be
   published in a Lab repository. Its data must be a
   [release dataset](#a-model-needs-a-release-dataset). If it is not, release the
   dataset first. With identical data, no model is trained or scored again.
2. **Name it.** Choose `usem-<size>-<language>`.
3. **Register it.** Add a `Release` to `RELEASES` in
   `tools/usem_embedded/release.py` with its Lab folder, control, loss limit and
   packed ceiling from the [specification](specification.md). Pin the Lab
   repository, revision and the six file checksums in
   `tools/usem_embedded/pins.py`.
4. **Build.** For English, run `just usem_embedded release-build --repository <name> --lab
   <lab> --potion-scores <dir> --out <folder>`. For a language edition, pin the
   validation and test score checksums in `pins.py` and run
   `just usem_embedded release-build --repository <name> --lab <lab> --out <folder>`.
   The edition Lab includes both references in its score files.
   The command checks the pinned checksums
   and the packed image, and refuses an image above the ceiling. It writes
   `manifest.json`, `SHA256SUMS` and `evaluation.json`.
5. **Upload privately.** Create the Hugging Face repository with `--private`,
   add `LICENSE`, `NOTICE` and a first `README.md`, and upload the folder.
   Record the commit.
6. **Download the pinned commit.** Download it into a new folder, then run
   `shasum -a 256 -c SHA256SUMS` and `just usem_embedded release-check --folder
   <folder>`. The check names the damaged or missing model file, or a `manifest.json` that does
   not describe the image. A download made
   without Git LFS leaves a pointer of about 130 bytes in `packed.bin`, which
   fails here.
7. **Check the host and the board.** On the local, unpushed `bench` branch of
   esp-agent, register the release and copy the verified download. Run
   `just test_bench`, and then `just baseline_s3 <model>` for Potion, the
   release and Potion again, on one board in one session. Repeat the release
   with `--features usem-fixture`. The host and the board must reproduce
   `reference.json` within `1e-5` per component. Judge the release against the
   first Potion run:
   - warm search and warm turn at most 1.25 ×;
   - zero allocations on a warmed search;
   - peak heap at most 90% and stack at most 75% of what is available;
   - cold latency at most 500 ms;
   - a firmware image smaller than Potion's.

   Record the failing cases by label for every model, and write `board.json`.
8. **Write the README.** Use the sections below. Upload it with `board.json`,
   record the new commit, download it again and check that `SHA256SUMS` did not
   change.
9. **Ask the maintainer.** Show the rendered README, the evidence, every missed
   limit and the board results, and wait for approval of each model.
10. **Publish.** Make the repository public and tag the approved commit `v1`.
    Never move a tag.
11. **Check as a stranger.** Download the tag without a token, run
    `SHA256SUMS` and `release-check` again, and open the model page.
12. **Register in this repository.** Add the submodule under `models/`, pinned
    to the tagged commit, and update the registry in `README.md` and
    `docs/src/index.md`, and the section of [Release models](models.md).

### Model README sections

Every model release README starts with the front matter (`license`, `base_model`,
`library_name`, `language`, `datasets` and `tags`), the title, and the µSEM logo
from `https://usem.veeso.dev/logotype-200.png`. The sections follow in this
order:

1. **Purpose.** What the model is for, what it is not for, and when to pick the
   other size. State that the size counts weights, with the packed bytes beside
   it.
2. **At a glance.** Vocabulary by width, parameters, precision, packed bytes,
   maximum tokens, license and the SHA-256 of `packed.bin`.
3. **Metrics.** The absolute validation and test scores of the model, with case
   counts and general English, and no other model beside them. Add the board
   table with the exact tested configuration. Comparisons stay in
   `evaluation.json` and the reports.
4. **Known limits.** The weak subsets, the failing board cases, and the warning
   never to reuse vectors or prototypes of another model, all in absolute terms.
5. **Usage.** Download a pinned revision and verify it, load it with Python, name
   the standard files for any other runtime, and then show a microcontroller
   loader. The model does not depend on esp-agent, which appears only as one
   loader of `packed.bin`.
6. **How it was made.** The parent, the release dataset and every other source at
   its revision, with the reports.
7. **Files**, **Versions** and **License**.

## A new language

A language other than English needs its own release dataset, its own reference model and
the loss limits of the [specification](specification.md). Do not reuse the
English scores, the English prototypes or the English `reference.json`. `zh`
is Simplified Chinese here, in every card and in [the names](naming.md).

The five editions of [#110](https://github.com/veeso/esp-agent/issues/110)
followed these steps. Each command is described in
[How we build and test µSEM models](experiment-tooling.md).

1. **Translate.** `language-work` lists what to translate from the English
   dataset: the passages, the questions and the baseline texts, and the
   authored commands. MASSIVE commands are not translated, because MASSIVE
   already has them in each language. `language-translate` runs a machine
   translator and can be stopped and started again. Text that a machine
   translates badly, such as authored commands, goes to a language model.
2. **Check.** `language-check` flags empty, untranslated and
   identifier-losing translations, those that stopped at the token limit, and
   a list of 36 Traditional characters in `zh`. It does not see a passage that
   lost a sentence and still ends normally, nor a Traditional character outside
   that list, so read a sample of the translations as well.
   Translate every flagged held-out item again, and read the ones that are
   correct as they are.
3. **Build.** `language-build` writes a dataset with the same record ids,
   splits and surviving links. It removes training commands that match held-out
   commands and training passages that match held-out passages after normalization.
   Text can still overlap across categories.
4. **Review.** `language-review` includes the test commands, queries,
   passages, general retrieval questions and paragraphs, and the baseline
   texts. The original packets for the five languages omitted the general
   questions and paragraphs despite the broader scope in the manifests.
   Verify the packet against each test table. Plant wrong translations first
   and require that the reviewer catches nearly all of them. Record the
   actual scope and whether a person or an AI reviewed the data in the
   manifest, card and README.
5. **Align.** Pin the corpus manifest and baseline checksums in `pins.py`.
   `edition-train` cuts a WordPiece vocabulary from a multilingual
   model, starts the rows from a multilingual Potion, and fits them to the
   vectors that the English release gives the parallel English text.
   It scores each run on validation and exports one winner per size.
6. **Judge.** Run `edition-score` on the two exported models for validation,
   then once for `test` after the choice and the review.
7. **Release.** Follow "Release a dataset" and "Release a model" above, with the
   edition's own dataset. Pack with the pinned `esp-agent-pack`, and register
   the editions in the local esp-agent branch so that one session measures
   them all.
