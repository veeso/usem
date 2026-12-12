# Release a model

This is the procedure that published [µSEM-500K-en and µSEM-1M-en](models.md).
Follow it for every later release, in this order. Every step has a command or a
file to check, and a release is not done until the last step is.

Use the names of [Model names](naming.md): the official name in prose and the
repository name in paths and code.

## Procedure

1. **Pick a candidate.** Take the Lab folder that a research report chose, with
   its size-matched control. Its scores and its `SHA256SUMS` must already be
   published in a Lab repository. No model is trained or scored again.
2. **Name it.** Choose `usem-<size>-<language>`.
3. **Register it.** Add a `Release` to `RELEASES` in
   `tools/usem_embedded/release.py` with its Lab folder, control, loss limit and
   packed ceiling from the [specification](specification.md). Pin the Lab
   repository, revision and the six file checksums in
   `tools/usem_embedded/pins.py`.
4. **Build.** Run `just usem_embedded release-build --repository <name> --lab
   <lab> --potion-scores <dir> --out <folder>`. It checks the pinned checksums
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

## README sections

Every release README starts with the front matter (`license`, `base_model`,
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
6. **How it was made.** The parent and every source at its revision, with the
   reports.
7. **Files**, **Versions** and **License**.

## A new language

A language other than English needs its own split, its own reference model and
the loss limits of the [specification](specification.md). Do not reuse the
English scores, the English prototypes or the English `reference.json`.
