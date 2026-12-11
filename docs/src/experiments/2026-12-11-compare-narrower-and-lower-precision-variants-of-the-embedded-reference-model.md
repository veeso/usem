<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Compare narrower and lower-precision variants of the embedded reference model

## Abstract

We asked what the embedded reference model loses when its table stores fewer
bytes per value or fewer values per row. From its 16,000 × 64 F32 table we
built 11 variants: widths 64, 32 and 16 (the narrow ones by PCA, with no
retraining), each in F32, F16, INT8 with one scale per table and INT8 with one
scale per row. At width 64, F16 and INT8 per row keep the reference's scores
on the held-out test split. INT8 per row packs into 1,332,152 bytes instead of
4,340,136. INT8 per table fails because it makes more wrong actions. Every
32 and 16 dimension variant loses far more than allowed, with the same loss
in F32, so the width causes it and not the precision. All sizes and scores are
host results. Nothing ran on a board.

## Introduction

[veeso/esp-agent#84][i84] asks what precision alone buys, because smaller
weights free flash for the rest of the firmware. The question here is whether
F16 or INT8 storage, and whether 32 or 16 dimensions, keep the quality of the
embedded reference model on embedded commands and manuals.

The study departs from the issue text in three ways, decided by the maintainer
on 2026-12-11:

- The reference is the model of [veeso/esp-agent#88][i88], not Potion 2M. It
  already finds more manual answers than Potion and routes commands within the
  limits, so Potion was neither converted nor scored.
- Widths 32 and 16 were added, made with PCA only.
- The study is host only. Board cost goes to [veeso/esp-agent#85][i85].

## Methods

### Pinned inputs

| Input               | Revision                                                                                                                                      |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Reference model     | folder `c3-embedded-adapted` of [`veeso/usem-lab-potion-2m-embedded-en`][ref] at `24153ed1a280396342271b3163d1174b1764e4cb`                   |
| `model.safetensors` | SHA-256 `6b4ff8a08a4b6d82afc1e641fe4efe0e3f8f478fb69875be49cd60dfe383b383`                                                                    |
| `tokenizer.json`    | SHA-256 `eb2851b9eb7b73b2194d5bc2866762a2d8d8b1c745491c5d870cd92b4e5d083c`                                                                    |
| `model.bin`         | SHA-256 `29573168b9a88b69e73caf58360f23290bf9ca00331af5bc88c45b7218ff555e`, 4,340,136 bytes                                                   |
| Split               | [`veeso/usem-lab-en-splits`][split] at `fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`, salt `usem-0.8-en-v1`                                      |
| Output              | [`veeso/usem-lab-embedded-en-precision-width`][lab] at `5fc34580094be7c7b2da6e43f489a884649d4e46`; `manifest.json` lists every file's SHA-256 |

The tool refuses a reference folder whose checksums differ.

### Variants

Tokenizer, vocabulary, pooling (mean of rows, L2 normalization, 512 tokens,
`[UNK]` dropped) and corpus are the same for all. Only the rows change.

- **Width.** `sklearn.decomposition.PCA(n_components=width, svd_solver="full",
  random_state=42)` fitted on all 16,000 reference rows, centered, output as
  float32. Width 64 keeps the reference rows themselves. Lower precision is
  applied after the projection.
- **F16.** IEEE binary16, round to nearest even. A value beyond ±65,504 is an
  error.
- **INT8.** Symmetric: `scale = max(abs(x)) / 127` over the table or the row,
  `q = clip(rint(x / scale), -127, 127)`, so -128 is never used. A scale of 0
  gives zero codes.

Each variant is scored from its weights decoded to float32, which gives the
same result as decoding the stored bytes before pooling.

### Image layout

F32 variants use the version 1 image that esp-agent loads today. The code
writes the reference's own `model.bin` back byte for byte. The vocabulary
region is copied verbatim into every image. The other encodings use this
**proposed** version 2, little-endian with u32 fields. Zero padding fills the
gaps up to each aligned offset.

| Offset | Size | Field                                                      |
| -----: | ---: | ---------------------------------------------------------- |
|      0 |    8 | magic `b"ESPAGENT"`                                        |
|      8 |    4 | version `2`                                                |
|     12 |    4 | `vocab_size`                                               |
|     16 |    4 | `dim`                                                      |
|     20 |    4 | `unk_id`                                                   |
|     24 |    4 | `max_chars_per_word`                                       |
|     28 |    4 | `vocab_offset` (= 64)                                      |
|     32 |    4 | `vocab_len`                                                |
|     36 |    4 | `dtype`: 0 f32, 1 f16, 2 i8                                |
|     40 |    4 | `scale_mode`: 0 none, 1 table, 2 row                       |
|     44 |    4 | `scales_offset` (multiple of 4)                            |
|     48 |    4 | `scales_len` (bytes of f32 scales: 0, 4 or `vocab_size×4`) |
|     52 |    4 | `table_offset` (multiple of 4)                             |
|     56 |    4 | `table_len` (`vocab_size × dim × bytes per weight`)        |
|     60 |    4 | reserved `0`                                               |

A weight is its stored value times the scale when there is one (`scale_mode`
1 or 2). The f32 scales start at `scales_offset`, one for the table or one per
row in row order, and the table is row-major.

### Scores and limits

- **Command routing:** share of commands accepted with the right intent under
  esp-agent's default match policy (similarity 0.20, margin 0.15, known-token
  ratio 0.5), with 8 training examples per intent.
- **Wrong actions:** negative commands the policy accepts.
- **Manual Hit@3:** share of questions with their passage among the first
  three of every `validation` and `test` passage.
- **SQuAD Hit@3:** general English, reported only.
- **Vector error:** the decoded table against the F32 table of the same width.
- **Recall@10:** the share of each text's ten nearest texts under the
  reference that the variant keeps, over the split's manual questions and the
  validation and test passages.

A variant passes when routing and Hit@3 both exceed 0.95 times the reference
and lose at most 2 points at width 64, 3 at width 32 and 5 at width 16 (the
1M, 500K and 250K limits of the [specification][spec]), with no more wrong
actions. The limits were fixed before scoring. On validation, each width takes
the passing variant with the smallest packed image. The test split was scored
once, for all variants, after that selection was written down. Sizes gate
nothing.

The firmware figure is a host estimate: `4,561,888 − 4,340,136 + packed
bytes`, from the reference's S3 image measured in the [#88 report][r88].

### Reproduction

```sh
just fetch_model experiments/usem-lab-potion-2m-embedded-en
just fetch_model experiments/usem-lab-en-splits
git -C experiments/usem-lab-potion-2m-embedded-en lfs pull
git -C experiments/usem-lab-en-splits lfs pull
just usem_embedded compact \
  --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted --out lab
for split in validation test; do
  just usem_embedded score-compact \
    --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted \
    --lab lab --dataset experiments/usem-lab-en-splits \
    --split "$split" --out "lab/scores/$split.json"
done
```

A second build on the same Apple Silicon machine gave a `manifest.json` byte
identical to the published one.

## Results

### Bytes

Packed bytes include the header, the vocabulary (the tokenizer), the scales,
the weights and the padding.

| Variant               | Header | Vocabulary | Padding | Scales |     Table |    Packed | Firmware (host estimate) | Packed saving |
| --------------------- | -----: | ---------: | ------: | -----: | --------: | --------: | -----------------------: | ------------: |
| `d64-f32` (reference) |     48 |    244,088 |       0 |      0 | 4,096,000 | 4,340,136 |                4,561,888 |               |
| `d64-f16`             |     64 |    244,088 |       0 |      0 | 2,048,000 | 2,292,152 |                2,513,904 |         47.2% |
| `d64-int8-table`      |     64 |    244,088 |       0 |      4 | 1,024,000 | 1,268,156 |                1,489,908 |         70.8% |
| `d64-int8-row`        |     64 |    244,088 |       0 | 64,000 | 1,024,000 | 1,332,152 |                1,553,904 |         69.3% |
| `d32-f32`             |     48 |    244,088 |       0 |      0 | 2,048,000 | 2,292,136 |                2,513,888 |         47.2% |
| `d32-f16`             |     64 |    244,088 |       0 |      0 | 1,024,000 | 1,268,152 |                1,489,904 |         70.8% |
| `d32-int8-table`      |     64 |    244,088 |       0 |      4 |   512,000 |   756,156 |                  977,908 |         82.6% |
| `d32-int8-row`        |     64 |    244,088 |       0 | 64,000 |   512,000 |   820,152 |                1,041,904 |         81.1% |
| `d16-f32`             |     48 |    244,088 |       0 |      0 | 1,024,000 | 1,268,136 |                1,489,888 |         70.8% |
| `d16-f16`             |     64 |    244,088 |       0 |      0 |   512,000 |   756,152 |                  977,904 |         82.6% |
| `d16-int8-table`      |     64 |    244,088 |       0 |      4 |   256,000 |   500,156 |                  721,908 |         88.5% |
| `d16-int8-row`        |     64 |    244,088 |       0 | 64,000 |   256,000 |   564,152 |                  785,904 |         87.0% |

### Vector error and neighbors

| Variant          | Max abs |   RMSE | Relative Frobenius | Mean row cosine | Min row cosine | Recall@10 validation | Recall@10 test |
| ---------------- | ------: | -----: | -----------------: | --------------: | -------------: | -------------------: | -------------: |
| `d64-f16`        |   0.016 | 0.0016 |            0.00021 |        1.000000 |         1.0000 |                1.000 |          1.000 |
| `d64-int8-table` |   0.192 | 0.1108 |            0.01396 |        0.999609 |         0.0000 |                0.978 |          0.978 |
| `d64-int8-row`   |   0.187 | 0.0506 |            0.00637 |        0.999980 |         0.9999 |                0.994 |          0.994 |
| `d32-f32`        |   0.000 | 0.0000 |            0.00000 |        1.000000 |         1.0000 |                0.537 |          0.535 |
| `d32-f16`        |   0.016 | 0.0018 |            0.00021 |        1.000000 |         1.0000 |                0.537 |          0.535 |
| `d32-int8-table` |   0.217 | 0.1253 |            0.01409 |        0.999842 |         0.9895 |                0.536 |          0.534 |
| `d32-int8-row`   |   0.215 | 0.0500 |            0.00563 |        0.999984 |         0.9999 |                0.537 |          0.535 |
| `d16-f32`        |   0.000 | 0.0000 |            0.00000 |        1.000000 |         1.0000 |                0.299 |          0.294 |
| `d16-f16`        |   0.016 | 0.0020 |            0.00021 |        1.000000 |         1.0000 |                0.299 |          0.294 |
| `d16-int8-table` |   0.217 | 0.1254 |            0.01283 |        0.999866 |         0.9885 |                0.300 |          0.295 |
| `d16-int8-row`   |   0.214 | 0.0471 |            0.00482 |        0.999989 |         1.0000 |                0.299 |          0.294 |

The minimum row cosine of 0 in `d64-int8-table` is the `.` token. Its largest
value, 0.16, is under half the table's step of 0.38, so its row becomes zeros.

### Validation

523 commands, 767 negatives, 278 manual questions, 182 SQuAD questions.
Differences are against the reference in points with paired bootstrap 95%
intervals.

| Variant          | Routing | Difference             | Wrong actions | Hit@3 | Difference             | SQuAD Hit@3 | Difference             | Passes             |
| ---------------- | ------: | ---------------------- | ------------: | ----: | ---------------------- | ----------: | ---------------------- | ------------------ |
| `d64-f32`        |   19.1% |                        |            10 | 62.9% |                        |       58.2% |                        | reference          |
| `d64-f16`        |   19.1% | 0.0 (0.0 to 0.0)       |            10 | 62.9% | 0.0 (0.0 to 0.0)       |       58.2% | 0.0 (0.0 to 0.0)       | yes                |
| `d64-int8-table` |   19.3% | 0.2 (0.0 to 0.6)       |            11 | 61.5% | -1.4 (-3.2 to 0.0)     |       58.2% | 0.0 (0.0 to 0.0)       | no: wrong actions  |
| `d64-int8-row`   |   19.1% | 0.0 (0.0 to 0.0)       |            10 | 62.9% | 0.0 (0.0 to 0.0)       |       58.2% | 0.0 (0.0 to 0.0)       | yes                |
| `d32-f32`        |   11.9% | -7.3 (-9.9 to -4.6)    |             8 | 39.2% | -23.7 (-29.5 to -18.4) |       44.0% | -14.3 (-20.3 to -8.2)  | no: routing, Hit@3 |
| `d32-f16`        |   11.9% | -7.3 (-9.9 to -4.6)    |             8 | 39.2% | -23.7 (-29.5 to -18.4) |       44.0% | -14.3 (-20.3 to -8.2)  | no: routing, Hit@3 |
| `d32-int8-table` |   11.9% | -7.3 (-9.9 to -4.6)    |             8 | 39.2% | -23.7 (-29.5 to -18.4) |       44.5% | -13.7 (-19.8 to -7.7)  | no: routing, Hit@3 |
| `d32-int8-row`   |   11.9% | -7.3 (-9.9 to -4.6)    |             8 | 39.6% | -23.4 (-29.1 to -18.0) |       44.0% | -14.3 (-20.3 to -8.2)  | no: routing, Hit@3 |
| `d16-f32`        |    5.0% | -14.2 (-17.4 to -10.9) |            10 | 15.5% | -47.5 (-54.0 to -41.4) |       29.1% | -29.1 (-36.8 to -21.4) | no: routing, Hit@3 |
| `d16-f16`        |    5.0% | -14.2 (-17.4 to -10.9) |            10 | 15.5% | -47.5 (-54.0 to -41.4) |       29.1% | -29.1 (-36.8 to -21.4) | no: routing, Hit@3 |
| `d16-int8-table` |    5.0% | -14.2 (-17.4 to -10.9) |             9 | 15.1% | -47.8 (-54.3 to -41.4) |       29.1% | -29.1 (-36.8 to -21.4) | no: routing, Hit@3 |
| `d16-int8-row`   |    5.0% | -14.2 (-17.4 to -10.9) |            10 | 15.5% | -47.5 (-54.0 to -41.4) |       29.7% | -28.6 (-36.3 to -20.9) | no: routing, Hit@3 |

**Selection, written down before the test split was scored:** `d64-int8-row`
at width 64. Nothing at widths 32 and 16.

### Test

438 commands, 745 negatives, 442 manual questions, 141 SQuAD questions.

| Variant          | Routing | Difference             | Wrong actions | Hit@3 | Difference             | SQuAD Hit@3 | Difference             | Passes                            |
| ---------------- | ------: | ---------------------- | ------------: | ----: | ---------------------- | ----------: | ---------------------- | --------------------------------- |
| `d64-f32`        |   19.9% |                        |            10 | 65.6% |                        |       61.7% |                        | reference                         |
| `d64-f16`        |   19.9% | 0.0 (0.0 to 0.0)       |            10 | 65.6% | 0.0 (0.0 to 0.0)       |       61.7% | 0.0 (0.0 to 0.0)       | yes                               |
| `d64-int8-table` |   19.6% | -0.2 (-0.7 to 0.0)     |            12 | 65.8% | 0.2 (0.0 to 0.7)       |       62.4% | 0.7 (0.0 to 2.1)       | no: wrong actions                 |
| `d64-int8-row`   |   19.9% | 0.0 (0.0 to 0.0)       |            10 | 65.8% | 0.2 (0.0 to 0.7)       |       61.7% | 0.0 (0.0 to 0.0)       | yes                               |
| `d32-f32`        |   12.8% | -7.1 (-9.8 to -4.3)    |             8 | 45.9% | -19.7 (-24.0 to -15.6) |       44.7% | -17.0 (-24.1 to -10.6) | no: routing, Hit@3                |
| `d32-f16`        |   12.8% | -7.1 (-9.8 to -4.3)    |             8 | 46.2% | -19.5 (-23.8 to -15.4) |       44.7% | -17.0 (-24.1 to -10.6) | no: routing, Hit@3                |
| `d32-int8-table` |   13.0% | -6.8 (-9.6 to -4.1)    |             9 | 46.6% | -19.0 (-23.3 to -14.9) |       45.4% | -16.3 (-23.4 to -9.2)  | no: routing, Hit@3                |
| `d32-int8-row`   |   12.8% | -7.1 (-9.8 to -4.3)    |             6 | 45.9% | -19.7 (-24.0 to -15.6) |       44.7% | -17.0 (-24.1 to -10.6) | no: routing, Hit@3                |
| `d16-f32`        |    4.3% | -15.5 (-19.2 to -12.1) |            23 | 20.6% | -45.0 (-49.8 to -40.5) |       29.1% | -32.6 (-41.1 to -24.1) | no: routing, Hit@3, wrong actions |
| `d16-f16`        |    4.3% | -15.5 (-19.2 to -12.1) |            23 | 20.6% | -45.0 (-49.8 to -40.5) |       29.1% | -32.6 (-41.1 to -24.1) | no: routing, Hit@3, wrong actions |
| `d16-int8-table` |    4.6% | -15.3 (-18.9 to -11.9) |            22 | 21.0% | -44.6 (-49.3 to -40.0) |       29.1% | -32.6 (-41.1 to -24.1) | no: routing, Hit@3, wrong actions |
| `d16-int8-row`   |    4.3% | -15.5 (-19.2 to -12.1) |            21 | 20.6% | -45.0 (-49.8 to -40.5) |       29.1% | -32.6 (-41.1 to -24.1) | no: routing, Hit@3, wrong actions |

Test agrees with validation on which variants pass. `d64-f16` gives the same
outcome as the reference on every case. `d64-int8-row` differs on one manual
question, which it finds and the reference misses.

`d64-int8-table` fails on wrong actions only: one more on validation ("c. n.
n. headlines") and two more on test ("mail send to ashok", "what are the
estimated temperatures this afternoon").

### Missing measurements

- Every board measurement: the built image, cold and warm timings, heap, stack
  and allocations.
- The frozen esp-agent 12/12 search and turn baseline, on host or board.
- Energy.

These belong to [veeso/esp-agent#85][i85] for the encodings and to
[veeso/esp-agent#87][i87] for the widths. esp-agent cannot load F16 or INT8
today.

## Discussion

**Decision:** carry INT8 with one scale per row into the next experiments, with
F32 as its comparison. It meets the English limits and the 1M tolerance on
validation, which is what the [specification][spec] asks before an encoding
enters the first 500K trials. Nothing here is a release.

**Layout proposed for #85.** The version 2 image above with `dtype` 2 and
`scale_mode` 2: one f32 scale per row, then the INT8 table. It is 1,332,152
bytes, 3,007,984 fewer than the reference. The `reference.json` of
`d64-int8-row` gives the token ids and vectors to check Rust against. The open
question is board cost: whether decoding each weight and applying a row scale
while pooling stays within 1.25 times the F32 warm search and turn times.

**F16** also passes and is the fallback if INT8 decoding costs too much, at
2,292,152 bytes. That is above the 2,000,000 byte ceiling the specification
sets for a dedicated language edition.

**Neither passing variant reaches the 1 MB target.** The vocabulary alone is
244,088 bytes and 1,024,000 INT8 weights do not fit in what is left.

**Negative results.**

- **INT8 with one scale per table** saves 63,996 bytes over per-row scales and
  costs quality. One large value sets the step for every row, which zeroes the
  `.` row. Putting that row back (an exploratory run on validation, outside
  the protocol) removed the extra validation wrong action, but the two test
  cases contain no period, so the coarse step also moves other close
  decisions. Do not use it.
- **PCA to 32 or 16 dimensions** fails by a wide margin: at 32, Hit@3 falls
  from 65.6% to 45.9% on test. The F32 projection loses as much as its INT8
  copies. The 32 kept components hold 64% of the table's variance and the 16
  hold 38%, so there is little redundancy to remove. An exploratory run on
  validation, outside the protocol, found that centering alone costs 3.6
  points of Hit@3 at full width, and that an uncentered SVD still reaches only
  42.4% at 32 and 16.9% at 16.

**What it does not support.** That 32 or 16 dimensions cannot work. A
projected table is not a trained one: #87 needs weights learned at the narrow
width to judge it. Until then, 8,000 × 64 is the safer first 500K trial: its
row width works here, and only its vocabulary is untested. These scores also
compare tables with each other. Routing is about one command in five for every
passing model, because the default match policy rejects most commands as
uncertain.

**Limits.** The held-out questions were drafted by a model and approved by one
reviewer. Train and validation data are unreviewed. One vocabulary, one
reference table and one split were tested.

**What can proceed.**

- [#85][i85] can implement the version 2 loader and measure `d64-int8-row`
  against F32 on the S3.
- [#86][i86] can keep F32 as planned and add INT8 per row to its tables.
- [#87][i87] can compare widths with trained narrow students; PCA projections
  are ruled out.

## References

- [veeso/esp-agent#84][i84], the research question
- [veeso/esp-agent#111][i111], the family tracker
- [`veeso/usem-lab-embedded-en-precision-width`][lab], the variants, images and
  scores
- [`veeso/usem-lab-potion-2m-embedded-en`][ref], the reference model
- [`veeso/usem-lab-en-splits`][split], the frozen split
- [#88 experiment report][r88]
- [µSEM family specification][spec]

[i84]: https://github.com/veeso/esp-agent/issues/84
[i85]: https://github.com/veeso/esp-agent/issues/85
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i111]: https://github.com/veeso/esp-agent/issues/111
[lab]: https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/tree/5fc34580094be7c7b2da6e43f489a884649d4e46
[r88]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
[ref]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[spec]: ../specification.md
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
