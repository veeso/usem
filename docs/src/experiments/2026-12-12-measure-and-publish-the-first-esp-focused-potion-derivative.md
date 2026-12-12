<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Measure and publish the first ESP-focused Potion derivative

## Abstract

The first µSEM releases had to be measured on the board and published, so that
firmware authors can download a model, check it and use it. We took the two
shapes chosen in [#87][i87], without training or scoring anything again, built
a release folder from each, checked every file against pinned checksums,
reproduced the fixture vectors on the host and on an ESP32-S3, and measured
both next to Potion 2M in one board session. **µSEM-500K-en** (8,000 × 64,
666,244 bytes packed) misses one quality limit against Potion on test: routing
is 19.63%, which is 94.5% of Potion's 20.78%, and the specification asks for
more than 95%. It also makes 11 wrong actions against 10 for C3, the 16,000
entry reference, and it answers the `off-topic` search case on the board, which
Potion leaves unanswered. **µSEM-1M-en** (16,000 × 64, 1,336,616 bytes packed)
misses no limit on test. Neither release misses a board limit: the firmware
images are 890,272 and 1,610,800 bytes against 8,238,512 for Potion, the peak
heap is 4,000 bytes, a warm search takes 513 and 522 µs against 616 µs, and the
board reproduces the fixture vectors within 8.94e-08 per component. The
maintainer approved both as `v1` on 2026-12-12. The specification also applies
its loss limits to general English, which the evaluation code does not count as
a shortfall. On that reading the 500K misses a second limit on test, and the
Discussion says so.

## Introduction

[#87][r87] chose a shape for each parameter budget on validation, and recorded
the test scores once. [veeso/esp-agent#89][i89] asks for the first measured
release on Hugging Face, and for a procedure that the later editions can reuse.
The shapes are not new: both release models copy the rows of C3, the 16,000
entry reference of [#88][r88], with the vocabulary cut to 8,000 entries for 500K
and kept at 16,000 for 1M, and both store the table as INT8 with one scale per
row ([#85][r85], [#86][r86]).

The questions are:

- Does the release build reproduce the published bytes and scores exactly?
- Does a download of the tagged revision pass its checksums and its fixture?
- Do the two releases stay within the quality and board limits of the
  [specification][spec] next to Potion 2M, measured in one session?
- Which limits are missed, and what does the maintainer decide?

The maintainer decided on 2026-12-12:

- The names are `µSEM-500K-en` and `µSEM-1M-en` in documents, `usem-500k-en`
  and `usem-1m-en` in repositories, and versions are Hugging Face tags.
- Nothing is trained or scored again. The scores are the recorded ones.
- Both repositories stay private until the maintainer approves them, and
  nothing is pushed to esp-agent.
- After reading the evidence the maintainer approved both releases as `v1`, on
  two conditions that became rules for every model README: it shows only the
  model's own scores, with no comparison against C3 or Potion, and its usage
  does not make esp-agent a requirement.

## Methods

### Pinned inputs

| Input               | Revision                                                                                                                                                                                                                                                                                   |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Control (Potion 2M) | [`minishlab/potion-base-2M`][potion] at `389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da`                                                                                                                                                                                                         |
| Reference (C3)      | folder `c3-embedded-adapted` of [`veeso/usem-lab-potion-2m-embedded-en`][ref] at `24153ed1a280396342271b3163d1174b1764e4cb`, F32                                                                                                                                                           |
| Source Lab          | [`veeso/usem-lab-embedded-en-shapes`][lab], folders `v8k-d64-copied-start-int8-row` and `v16k-d64-copied-start-int8-row`, at `081bc1e2d3df404dd15a0fa9d7dee2db6dc0afaf`; six file checksums pinned in `tools/usem_embedded/pins.py`                                                        |
| Splits              | [`veeso/usem-lab-en-splits`][split] at `fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`                                                                                                                                                                                                          |
| Packer              | esp-agent at `8751e222e8eded566dcaddad3de1f202eeb8cd72`, recorded in each manifest                                                                                                                                                                                                         |
| Board firmware      | esp-agent at `1df3bf9aa85a27dc8070164d02a79c89ec409731`, the baseline example, with a local branch `bench-89` (`10e762f`) that registers the releases and was never pushed                                                                                                                 |
| Board               | one ESP32-S3 (revision v0.2, 16 MB flash, 240 MHz, PSRAM not enabled), rustc 1.100.0-nightly, espup esp 1.100.0.0, espflash 4.7.0, release profile                                                                                                                                         |
| Releases            | [`veeso/usem-500k-en`][m500] at `9104adbb5a06b508ab2ffae979467b9aa2aa79d8` and [`veeso/usem-1m-en`][m1m] at `64a98346b026e8bda2d5bde78b4fc3099ac036d1`, both tagged `v1`. The README of each was corrected afterwards (last at `9f24433` and `c6a06b2`) and the model files did not change |

No score was recomputed. The Potion, C3, control and candidate scores of each
release come from the published `scores/validation.json` and `scores/test.json`
of the Lab, which scored all of them on the same cases. The release build refuses
files whose scores are not of the same cases.

### Limits and rules

All limits come from the [specification][spec] and from the plan, and were fixed
before the build.

- **Quality limits** against Potion on the same split: routing and Hit@3 above
  0.95 × Potion, a loss of at most 3 points for 500K and 2 points for 1M, and no
  more wrong actions than Potion. The same loss limits apply to general English.
- **Reference comparison** against C3, reported with the same limits.
- **Bytes:** the packed image is under 1,000,000 bytes for 500K and 1,500,000
  bytes for 1M.
- **Board limits** against the first Potion run of the same session: warm
  search and warm turn at most 1.25 times its value, zero allocations on a warmed
  search, peak heap at most 90% and stack at most 75% of what is available, cold
  latency at most 500 ms, and a firmware image smaller than Potion's.
- **Fixtures:** the vectors of `reference.json` are reproduced within `1e-5` per
  component on the host and on the board, with equal token ids on the host.

### Build, checks and board

`release-build` checks the six pinned checksums of the Lab folder, decodes the
packed image back to its rows, refuses an image above the ceiling, copies the six
model files and writes `SHA256SUMS`, `manifest.json` and `evaluation.json`.
`release-check` verifies the checksums, decodes the image again and compares the
fixture vectors. Each folder went to a private Hugging Face repository, was
downloaded at its commit and was checked again. The README was written after the
board session and uploaded with `board.json`, and the download was checked a
third time, so that the measurements are tied to the files of the release.

On the board, one session ran, in this order: Potion 2M, µSEM-500K-en,
µSEM-1M-en, Potion 2M again, then µSEM-500K-en and µSEM-1M-en with the
`usem-fixture` feature, which embeds the eight corpus texts and prints the
largest absolute difference from the host vectors. The host checks the packed
image of each release the same way, with `just test_bench`.

### Reproduction

```sh
just fetch_model experiments/usem-lab-embedded-en-shapes
just usem_embedded release-build --repository usem-500k-en \
  --lab experiments/usem-lab-embedded-en-shapes \
  --potion-scores <potion scores> --out <folder>
(cd <folder> && shasum -a 256 -c SHA256SUMS)
just usem_embedded release-check --folder <folder>

# local, unpushed esp-agent branch bench-89
source ~/export-esp.sh
just download_usem_release <dir>
just test_bench
just baseline_s3 <model>   # Potion, usem-500k-en, usem-1m-en, Potion again
```

The board run needs the Xtensa toolchain from `export-esp.sh` and a pseudo
terminal for the espflash monitor. The pre-commit hook of esp-agent needs the
same toolchain.

## Results

### Validation

**µSEM-500K-en**, folder `v8k-d64-copied-start-int8-row`, control `v16k-d32-pca-trained-int8-row`:

| Measure               | Candidate | Potion 2M |   Change against Potion |     C3 |       Change against C3 | Size-matched control |
| --------------------- | --------: | --------: | ----------------------: | -----: | ----------------------: | -------------------: |
| Routing accuracy      |    18.74% |    19.12% |  -0.38 (-1.53 to +0.76) | 19.12% |  -0.38 (-1.34 to +0.57) |               12.81% |
| Hit@3 on manuals      |    62.23% |    61.15% |  +1.08 (-3.24 to +5.76) | 62.95% |  -0.72 (-2.88 to +1.44) |               47.12% |
| General English Hit@3 |    53.85% |    63.74% | -9.89 (-18.13 to -1.65) | 58.24% | -4.40 (-10.99 to +2.75) |               43.41% |
| Wrong actions         |         8 |        15 |                      -7 |     10 |                      -2 |                    9 |

Limits missed against Potion: none. Against C3: none.

**µSEM-1M-en**, folder `v16k-d64-copied-start-int8-row`, control `v8k-d128-widened-trained-int8-row`:

| Measure               | Candidate | Potion 2M |   Change against Potion |     C3 |      Change against C3 | Size-matched control |
| --------------------- | --------: | --------: | ----------------------: | -----: | ---------------------: | -------------------: |
| Routing accuracy      |    18.93% |    19.12% |  -0.19 (-1.15 to +0.76) | 19.12% | -0.19 (-0.57 to +0.00) |               20.08% |
| Hit@3 on manuals      |    62.59% |    61.15% |  +1.44 (-3.24 to +6.12) | 62.95% | -0.36 (-1.08 to +0.00) |               68.71% |
| General English Hit@3 |    53.85% |    63.74% | -9.89 (-16.48 to -3.30) | 58.24% | -4.40 (-8.24 to -0.55) |               51.65% |
| Wrong actions         |        10 |        15 |                      -5 |     10 |                     +0 |                    9 |

Limits missed against Potion: none. Against C3: none.

### Test, scored once

**µSEM-500K-en**, folder `v8k-d64-copied-start-int8-row`, control `v16k-d32-pca-trained-int8-row`:

| Measure               | Candidate | Potion 2M |   Change against Potion |     C3 |        Change against C3 | Size-matched control |
| --------------------- | --------: | --------: | ----------------------: | -----: | -----------------------: | -------------------: |
| Routing accuracy      |    19.63% |    20.78% |  -1.14 (-3.20 to +0.91) | 19.86% |   -0.23 (-1.37 to +0.91) |               12.56% |
| Hit@3 on manuals      |    63.35% |    62.22% |  +1.13 (-2.04 to +4.30) | 65.61% |   -2.26 (-4.07 to -0.68) |               49.10% |
| General English Hit@3 |    50.35% |    60.28% | -9.93 (-19.15 to -1.42) | 61.70% | -11.35 (-19.15 to -3.55) |               46.81% |
| Wrong actions         |        11 |        12 |                      -1 |     10 |                       +1 |                   18 |

Limits missed against Potion: `routing_accuracy`. Against C3: `wrong_actions`.

**µSEM-1M-en**, folder `v16k-d64-copied-start-int8-row`, control `v8k-d128-widened-trained-int8-row`:

| Measure               | Candidate | Potion 2M |  Change against Potion |     C3 |      Change against C3 | Size-matched control |
| --------------------- | --------: | --------: | ---------------------: | -----: | ---------------------: | -------------------: |
| Routing accuracy      |    19.86% |    20.78% | -0.91 (-2.74 to +0.91) | 19.86% | +0.00 (+0.00 to +0.00) |               21.23% |
| Hit@3 on manuals      |    65.84% |    62.22% | +3.62 (+0.45 to +6.79) | 65.61% | +0.23 (-0.68 to +1.36) |               68.55% |
| General English Hit@3 |    59.57% |    60.28% | -0.71 (-7.80 to +6.38) | 61.70% | -2.13 (-7.09 to +2.84) |               54.61% |
| Wrong actions         |        10 |        12 |                     -2 |     10 |                     +0 |                   12 |

Limits missed against Potion: none. Against C3: none.

Test holds 438 commands, 745 negative commands, 442 manual queries and 141
general questions. Validation holds 523, 767, 278 and 182. Changes are in
points, with the paired 95% interval of a bootstrap of 10,000 resamples. The
size-matched control is the trained candidate of another shape of the same budget
that [#87][r87] scored, named above each table.

### Bytes

| Release      | Vocabulary × width | Parameters | Packed bytes | Vocabulary bytes | Scales |   Ceiling |  Margin |
| ------------ | ------------------ | ---------: | -----------: | ---------------: | -----: | --------: | ------: |
| µSEM-500K-en | 8,000 × 64         |    512,000 |      666,244 |          122,179 | 32,000 | 1,000,000 | 333,756 |
| µSEM-1M-en   | 16,000 × 64        |  1,024,000 |    1,336,616 |          248,549 | 64,000 | 1,500,000 | 163,384 |

Both images are within their ceilings. The vocabulary is 122,179 bytes for 8,000
entries, and the scales are one 32-bit float per row.

### Board

| Session order | Model                     | Firmware bytes | Peak heap | Stack used | Search cold / warm µs | Turn cold / warm µs | Warmed search allocations | Search passed | Turn passed | Fixture max abs difference |
| ------------: | ------------------------- | -------------: | --------: | ---------: | --------------------: | ------------------: | ------------------------: | ------------: | ----------: | -------------------------: |
|             1 | potion-base-2M            |      8,238,512 |     4,000 |      4,144 |           1,520 / 616 |       2,013 / 3,019 |                         0 |      10 of 12 |    12 of 12 |                            |
|             2 | usem-500k-en              |        890,272 |     4,000 |      4,144 |           1,072 / 513 |       2,022 / 2,942 |                         0 |      10 of 12 |    12 of 12 |                            |
|             3 | usem-1m-en                |      1,610,800 |     4,000 |      4,144 |           1,153 / 522 |       2,017 / 2,943 |                         0 |      11 of 12 |    12 of 12 |                            |
|             4 | potion-base-2M (again)    |      8,238,512 |     4,000 |      4,144 |           1,520 / 616 |       2,012 / 3,019 |                         0 |      10 of 12 |    12 of 12 |                            |
|             5 | usem-500k-en with fixture |        907,008 |     4,000 |      4,176 |           1,047 / 512 |       2,016 / 3,005 |                         0 |      10 of 12 |    12 of 12 |                   8.94e-08 |
|             6 | usem-1m-en with fixture   |      1,622,048 |     4,000 |      4,176 |           1,147 / 515 |       2,022 / 3,005 |                         0 |      11 of 12 |    12 of 12 |                   8.94e-08 |

The second Potion run matches the first except for the cold turn, which is 1 µs
shorter, so the session did not drift. The
limits against the first Potion run are 770 µs (warm search), 3,774 µs (warm
turn), 66,370 bytes (peak heap) and 241,977 bytes (stack). Both releases are
within all of them, with zero allocations on a warmed search, and both images are
far below Potion's 8,238,512 bytes. The failing search cases are:

- Potion 2M: `motor-overheat` and `wire-display`, both ranking.
- µSEM-500K-en: `motor-overheat` (ranking) and `off-topic` (unsupported).
- µSEM-1M-en: `motor-overheat` (ranking).

All 12 turn cases pass for every model. µSEM-500K-en fails `off-topic`, which
Potion passes: it answers a question that no manual passage covers. Both
releases pass `wire-display`, which Potion fails.

### Download checks and fixtures

- A fresh download of each commit passes `shasum -a 256 -c SHA256SUMS` and
  `release-check`. The checksum file of the release commit is identical to that
  of the first upload, so the README and `board.json` were the only additions.
- A download of tag `v1` without credentials, made after the repositories were
  made public, passes the same two checks and resolves to the release commits.
- The largest fixture difference is 0 on the Python host, because
  `reference.json` was written by the same embedding, and 8.94e-08 on the Rust
  host and on the board, for both releases. The limit is 1e-5.
- The README example for esp-agent compiles and runs on a host project, online
  and with `cargo run --offline`, and returns the watchdog sentence for both
  models. The Python example returns vectors of shape (2, 64).

### Failure cases

Three search cases fail across the three models. `motor-overheat` fails for
every model. The decisive differences are the one the 500K adds (`off-topic`) and
the one both releases remove (`wire-display`). Under esp-agent's default policy
about one held-out command in five reaches the right intent for every model,
Potion included.

### Missing measurements

- One board and one session. The Potion repeat shows no drift, but nothing
  shows how other boards, temperatures or a PSRAM build behave.
- One training seed. The rows were copied from C3, so no training happened here,
  and the recorded scores come from one run of the earlier reports.
- The fixture difference on the Python host is zero by construction. The
  independent checks are the Rust host and the board.
- The firmware loads the models from esp-agent at a git revision, because
  esp-agent 0.7.0 on crates.io cannot load INT8. The READMEs name esp-agent
  0.8, which is not published yet, and their Rust example was compiled through
  that git revision.
- A prototype or stored vector of another model of equal width is accepted
  without an error ([veeso/esp-agent#119][i119]), and was not tested again here.

## Discussion

**µSEM-1M-en** misses no quality limit against Potion or C3 on test, and no
board limit. On validation it also misses none. It improves Hit@3 on manuals
against Potion on test (+3.62 points, interval +0.45 to +6.79), and its general
English retrieval is within the 2 point limit on test (−0.71 points) although
validation shows −9.89 points. The maintainer approved it as `v1`.

**µSEM-500K-en** misses the relative floor on test: routing is 94.5% of
Potion's, and the specification asks for more than 95%. The change is −1.14
points with an interval of −3.20 to +0.91, so it is not distinguishable from
zero, and the loss is within the 3 point limit. Against C3 it makes one more
wrong action (11 against 10) and loses 2.26 points of Hit@3, which is within its
limit. It also fails the `off-topic` board case that Potion passes. The
maintainer approved it as `v1` with these misses in its Known limits.

**General English.** The specification applies the loss limits to general English
as well, and the evaluation code reports it without counting it as a shortfall.
Read strictly, µSEM-500K-en loses 9.93 points on test (interval −19.15 to
−1.42) against a limit of 3 points, so it misses a second limit, and
µSEM-1M-en loses 9.89 points on validation against a limit of 2 points while it
is within the limit on test. The READMEs say that neither model is for general
English text, and show the scores. The maintainer saw them before approving.

**Model cards are absolute.** The comparisons in this report are the only place
they appear. The model README shows only the model's own scores and board
measurements, and its usage works in Python and in any runtime that reads the
files. esp-agent is one loader of `packed.bin`.

**What the next issues can use.**

- [veeso/esp-agent#116][i116] needs, per release, the repository, the tagged
  commit, the SHA-256 of `packed.bin`, the encoding `int8-row`, the esp-agent
  feature `int8` and the fixture of `reference.json`. They are in each
  `manifest.json` and README.
- [veeso/esp-agent#92][i92] has two English baselines at `v1`, with absolute
  scores, to compare against dedicated Italian and shared bilingual models of the
  same size.
- [veeso/esp-agent#109][i109] and [veeso/esp-agent#110][i110] can follow the
  [procedure](../releasing.md), the `release-build` and `release-check` commands
  and the board recipe. A new language needs its own split, its own reference
  and the loss limits of the specification.
- Closing the 500K gap would need retraining. It is out of scope here.

## References

- [veeso/esp-agent#89][i89]: this study.
- [veeso/esp-agent#87][i87] and its [report][r87]: the shapes.
- [veeso/esp-agent#88][i88] and its [report][r88]: the reference model.
- [veeso/esp-agent#85][i85] and its [report][r85]: precision.
- [veeso/esp-agent#86][i86] and its [report][r86]: vocabulary sizes.
- [veeso/esp-agent#116][i116]: the esp-agent catalog.
- [veeso/esp-agent#119][i119]: stale prototypes.
- [veeso/esp-agent#111][i111]: the umbrella issue.

[i85]: https://github.com/veeso/esp-agent/issues/85
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i89]: https://github.com/veeso/esp-agent/issues/89
[i92]: https://github.com/veeso/esp-agent/issues/92
[i109]: https://github.com/veeso/esp-agent/issues/109
[i110]: https://github.com/veeso/esp-agent/issues/110
[i111]: https://github.com/veeso/esp-agent/issues/111
[i116]: https://github.com/veeso/esp-agent/issues/116
[i119]: https://github.com/veeso/esp-agent/issues/119
[lab]: https://huggingface.co/veeso/usem-lab-embedded-en-shapes/tree/081bc1e2d3df404dd15a0fa9d7dee2db6dc0afaf
[m1m]: https://huggingface.co/veeso/usem-1m-en/tree/64a98346b026e8bda2d5bde78b4fc3099ac036d1
[m500]: https://huggingface.co/veeso/usem-500k-en/tree/9104adbb5a06b508ab2ffae979467b9aa2aa79d8
[potion]: https://huggingface.co/minishlab/potion-base-2M/tree/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da
[ref]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
[spec]: ../specification.md
[r85]: 2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md
[r86]: 2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md
[r87]: 2026-12-12-find-compact-embedding-dimensions-that-retain-useful-search-quality.md
[r88]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
