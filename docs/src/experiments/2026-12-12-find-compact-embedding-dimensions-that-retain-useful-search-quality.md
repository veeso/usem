<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Find compact embedding dimensions that retain useful search quality

## Abstract

Shorter vectors save flash and working memory, but only if the search quality
survives. We compared the shapes of the two parameter budgets of the family,
trained and untrained, at F32 and at INT8 with one scale per row: 16,000 × 32 and
8,000 × 64 for 500K, and 16,000 × 64 and 8,000 × 128 for 1M. Five starting
points were trained once each with the recipe of [#117][i117], which gives ten
candidates and 20 folders. A fixed rule picked one representative per shape on
validation, the ESP32-S3 measured the representatives, a second fixed rule
picked one shape per budget, and test was scored once. **500K: 8,000 × 64**
(the rows of [#86][r86], 666,244 bytes packed) has no validation shortfall and
no board miss, and misses one limit on test (11 wrong actions against 10 for the
16,000 entry reference, "C3"). 16,000 × 32 is a measured blocker: none of its
four candidates passes validation. **1M: 16,000 × 64** (the rows of #86,
1,336,616 bytes packed, within the 1,500,000 byte ceiling the maintainer set for 1M) has no shortfall
on either split and no board miss. 8,000 × 128 retrieves best on validation but
needs 6,608 bytes of peak heap and 775 µs per warm search, both over the board
limits. Halving the width of 16,000 entries destroys the search, doubling the
width of 8,000 entries gains retrieval at a cost on the board, vocabulary size
matters little between 8,000 and 16,000 entries, INT8 per row costs almost
nothing, and training did not help the shapes that were chosen.

## Introduction

[#84][r84] showed that narrowing the reference model without retraining loses
far more than the limits allow, and [#85][r85] selected INT8 with one scale per
row. [#86][r86] found that vocabularies of 16,000 and 8,000 entries keep the
quality of C3 at width 64, and [#117][r117] dropped the 4,000 entry vocabulary.
[veeso/esp-agent#87][i87] asks which combinations of width and vocabulary give
firmware authors a useful trade-off for the 500K and 1M budgets, with the
effects of width, vocabulary and precision reported separately.

The maintainer decided on 2026-12-12:

- The branch is `feat/87-compact-dimensions`.
- For 16,000 × 32 two starts are trained: the PCA projection of the 16,000 × 64
  rows and rows distilled from the teacher at width 32. Validation picks.
- A test miss does not undo the choice made on validation. Each miss is an open
  release question for [#89][i89].
- The stale prototype gap is tested on a local esp-agent branch, reported, and
  drafted as a follow-up issue for approval. Nothing is pushed to esp-agent.
- The ESP32-S3 on this machine may be used at any time.
- On 2026-12-12, after reading the results, the maintainer confirmed 8,000 × 64
  for 500K and 16,000 × 64 for 1M, and set the packed ceiling of µSEM-1M to
  1.5 MB (1,500,000 bytes). 500K stays under 1 MB (1,000,000 bytes). Whoever
  needs a smaller model than 1M can use 8,000 × 64.

## Methods

### Pinned inputs

| Input        | Revision                                                                                                                                                               |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Control (C3) | folder `c3-embedded-adapted` of [`veeso/usem-lab-potion-2m-embedded-en`][ref] at `24153ed1a280396342271b3163d1174b1764e4cb`, F32                                       |
| Start rows   | folders `v16k-f32` and `v8k-f32` of [`veeso/usem-lab-embedded-en-vocab-size`][lab86] at `b9d9351b6186e4a582987ccdb2e5b6f9d83c2967`, refused unless their SHA-256 match |
| Teacher      | [`BAAI/bge-base-en-v1.5`][teacher] at `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`                                                                                       |
| Split        | [`veeso/usem-lab-en-splits`][split] at `fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`. Training reads `train` only. General English (SQuAD) is reported only               |
| Packer       | `esp-agent-pack` of esp-agent at `8751e222e8eded566dcaddad3de1f202eeb8cd72`                                                                                            |
| Output       | [`veeso/usem-lab-embedded-en-shapes`][lab] at `19451c248ed74978849663fb57ddebd38309e7f7`, `manifest.json` lists the SHA-256 of every file                              |

### Shapes, starts and scaling

Four shapes, each with the tokenizer of its source folder: `v16k-d32` and
`v8k-d64` for 500K, `v16k-d64` and `v8k-d128` for 1M. Five starts give their
rows:

| Start              | Shape      | Rows                                                                                                  |
| ------------------ | ---------- | ----------------------------------------------------------------------------------------------------- |
| `v16k-d32-pca`     | `v16k-d32` | the PCA projection of the 16,000 × 64 rows onto 32 components                                         |
| `v16k-d32-teacher` | `v16k-d32` | 32 columns distilled from the teacher, scaled to the copied norm, zero for the five special tokens    |
| `v8k-d64-copied`   | `v8k-d64`  | `v8k-f32` as it is                                                                                    |
| `v16k-d64-copied`  | `v16k-d64` | `v16k-f32` as it is                                                                                   |
| `v8k-d128-widened` | `v8k-d128` | the 64 columns of `v8k-f32` and 64 columns distilled from the teacher, scaled to the norm of the copy |

The teacher columns use the PCA and SIF weighting of the C3 distillation. They
are scaled to the mean non-special row norm of the copied rows, because the fixed
learning rate of 0.2 would otherwise mean another recipe. A unit test pins the
scaling and the zero rows. The starts differ between widths, so the width effect
includes the effect of the start.

Each start is exported untrained and trained, as F32 and as INT8 with one scale
per row. The INT8 `model.safetensors` holds the decoded rows, which score as the
stored bytes do. A folder is named `<start>-<start|trained>-<encoding>`.

### Recipe

One fixed recipe, with no grid: `MultipleNegativesRankingLoss`, batch 2,048,
seed 42, CPU, the train negative commands as hard negatives (`triplet`), rate
0.2 and 3 epochs. This is the recipe that #117 selected. The F32 `model.safetensors` of trained `v8k-d64-copied` is byte for byte the
published #117 file (SHA-256
`3f2a86713e0b7bdf0d17086116c28b20e638f64734d4abcc7ab7addfe4ae957c`), and a second
build reproduced all 20 `model.safetensors` files exactly.

### Limits and rules

All fixed before training and never changed after a score was seen.

- **Quality limits** against C3 on the same split: routing and Hit@3 above
  0.95 × C3, at most 3 points of loss for 500K shapes and 2 points for 1M shapes,
  and no more wrong actions than C3.
- **Board limits** against the first `usem-d64-f32` run of the same session: warm
  search and warm turn at most 1.25 times its value, peak heap and stack at most its
  value plus 1,024 bytes, and zero allocations on a warmed search.
- **Representative of a shape**, on validation with INT8 per row: among its
  candidates without a shortfall, the highest Hit@3, then fewer wrong actions,
  then candidate order (untrained before trained, PCA before teacher). If none is
  without a shortfall: fewest shortfalls, then fewer wrong actions, then the
  highest Hit@3.
- **Shape of a budget:** among representatives with no validation shortfall and
  no board miss, the highest validation Hit@3, then fewer packed bytes, then lower
  warm search latency. If none qualifies, the budget is a blocker that names the
  closest shape.
- Packed and firmware bytes gate nothing here. Test is scored once, after
  `selection.json` was written. The selection code refuses a board run whose
  declared candidate is not the representative. It cannot see the weights on the
  board: the `Model` line that the firmware prints in each of the ten raw logs
  names the representative of its shape, and that is how the runs were checked.

### Board and fixtures

One ESP32-S3 (240 MHz, no PSRAM) ran the `baseline` firmware of each model in the
release profile, in one session, in this order: `usem-d64-f32`, F32 then INT8 per row
of each shape in the order of the table below, and `usem-d64-f32` again for drift.
The builds come from commit `305bdde` of the local esp-agent branch `bench-87`,
cut from `bench-117` (`7361936`), and never pushed. A second build of each shape
with the `usem-fixture` feature embeds the eight corpus texts, compares their
vectors with the host vectors and prints the largest absolute difference. The host
fixtures check every packed image the same way. The tolerance on both is 1e-5 per
component, with equal token ids on the host.

### Reproduction

```sh
just fetch_model experiments/usem-lab-potion-2m-embedded-en
just fetch_model experiments/usem-lab-en-splits
just fetch_model experiments/usem-lab-embedded-en-vocab-size
SCRATCH="$(mktemp -d)"
reference=experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted
dataset=experiments/usem-lab-en-splits
lab="$SCRATCH/lab"
just usem_embedded shapes-build --reference "$reference" \
  --vocab-lab experiments/usem-lab-embedded-en-vocab-size \
  --dataset "$dataset" --out "$lab"
just usem_embedded shapes-score --reference "$reference" --lab "$lab" \
  --dataset "$dataset" --split validation --out "$lab/scores/validation.json"
just usem_embedded shapes-representatives \
  --validation "$lab/scores/validation.json" --out "$lab/representatives.json"
cargo_host="$(cd ../esp-agent && just --evaluate host_cargo)"
git -C ../esp-agent switch --detach 8751e222e8eded566dcaddad3de1f202eeb8cd72
for f32 in "$lab"/*-f32; do
  base="${f32%-f32}"
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple \
    -p esp-agent-pack -- "$f32" "$f32/packed.bin")
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple \
    -p esp-agent-pack -- --encoding int8-row "$f32" "$base-int8-row/packed.bin")
done
just usem_embedded retrain-manifest --lab "$lab"
# measure on the board (local esp-agent branch bench-87), then write "$lab/board.json"
just usem_embedded shapes-select --validation "$lab/scores/validation.json" \
  --manifest "$lab/manifest.json" --board "$lab/board.json" --out "$lab/selection.json"
just usem_embedded shapes-score --reference "$reference" --lab "$lab" \
  --dataset "$dataset" --split test --out "$lab/scores/test.json"
just usem_embedded shapes-confirm --selection "$lab/selection.json" \
  --test "$lab/scores/test.json" --out "$lab/decision.json"
```

The published Lab model holds the result of this run, and the commands above
reproduce its model files byte for byte.

## Results

### Validation against C3

The representatives are `v16k-d32-pca-trained`, `v8k-d64-copied-start`,
`v16k-d64-copied-start` and `v8k-d128-widened-trained`. Deltas are in points,
with paired 95% intervals.

| Folder                            | Routing | Wrong actions |  Hit@3 | General Hit@3 |          Routing Δ pts |               Hit@3 Δ pts | Shortfalls vs C3                          |
| --------------------------------- | ------: | ------------: | -----: | ------------: | ---------------------: | ------------------------: | ----------------------------------------- |
| C3 (control)                      |  19.12% |            10 | 62.95% |        58.24% |                        |                           |                                           |
| v16k-d32-pca-start-f32            |  13.96% |            11 | 40.29% |        43.96% | -5.16 (-7.84 to -2.68) | -22.66 (-28.42 to -17.27) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-pca-start-int8-row       |  13.77% |            10 | 40.29% |        43.96% | -5.35 (-8.03 to -2.87) | -22.66 (-28.42 to -17.27) | routing_accuracy, hit_at_3                |
| v16k-d32-teacher-start-f32        |  15.68% |            30 | 26.62% |        40.11% | -3.44 (-6.88 to +0.00) | -36.33 (-42.81 to -29.86) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-teacher-start-int8-row   |  15.68% |            30 | 27.34% |        40.11% | -3.44 (-6.88 to -0.19) | -35.61 (-42.09 to -29.14) | routing_accuracy, hit_at_3, wrong_actions |
| v8k-d64-copied-start-f32          |  18.74% |             8 | 62.23% |        53.30% | -0.38 (-1.34 to +0.57) |    -0.72 (-3.24 to +1.80) | none                                      |
| v8k-d64-copied-start-int8-row     |  18.74% |             8 | 62.23% |        53.85% | -0.38 (-1.34 to +0.57) |    -0.72 (-2.88 to +1.44) | none                                      |
| v16k-d64-copied-start-f32         |  18.93% |            10 | 62.59% |        53.85% | -0.19 (-0.57 to +0.00) |    -0.36 (-1.08 to +0.00) | none                                      |
| v16k-d64-copied-start-int8-row    |  18.93% |            10 | 62.59% |        53.85% | -0.19 (-0.57 to +0.00) |    -0.36 (-1.08 to +0.00) | none                                      |
| v8k-d128-widened-start-f32        |  21.61% |             6 | 64.03% |        53.85% | +2.49 (+0.38 to +4.59) |    +1.08 (-2.52 to +4.68) | none                                      |
| v8k-d128-widened-start-int8-row   |  21.80% |             6 | 64.03% |        53.30% | +2.68 (+0.57 to +4.78) |    +1.08 (-2.52 to +4.68) | none                                      |
| v16k-d32-pca-trained-f32          |  12.81% |             9 | 47.12% |        43.41% | -6.31 (-8.99 to -3.63) | -15.83 (-20.86 to -10.79) | routing_accuracy, hit_at_3                |
| v16k-d32-pca-trained-int8-row     |  12.81% |             9 | 47.12% |        43.41% | -6.31 (-8.99 to -3.63) | -15.83 (-20.86 to -10.79) | routing_accuracy, hit_at_3                |
| v16k-d32-teacher-trained-f32      |  12.43% |            16 | 29.14% |        39.56% | -6.69 (-9.75 to -3.63) | -33.81 (-40.29 to -27.34) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-teacher-trained-int8-row |  12.43% |            16 | 29.50% |        39.56% | -6.69 (-9.75 to -3.63) | -33.45 (-39.93 to -26.98) | routing_accuracy, hit_at_3, wrong_actions |
| v8k-d64-copied-trained-f32        |  18.16% |            12 | 63.31% |        52.20% | -0.96 (-2.87 to +0.96) |    +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions           |
| v8k-d64-copied-trained-int8-row   |  17.97% |            11 | 63.31% |        52.75% | -1.15 (-3.25 to +0.76) |    +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions           |
| v16k-d64-copied-trained-f32       |  17.78% |            18 | 63.31% |        52.20% | -1.34 (-3.44 to +0.57) |    +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions           |
| v16k-d64-copied-trained-int8-row  |  17.78% |            17 | 63.31% |        52.20% | -1.34 (-3.44 to +0.57) |    +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions           |
| v8k-d128-widened-trained-f32      |  19.89% |             8 | 68.71% |        52.20% | +0.76 (-1.34 to +2.87) |    +5.76 (+1.80 to +9.71) | none                                      |
| v8k-d128-widened-trained-int8-row |  20.08% |             9 | 68.71% |        51.65% | +0.96 (-1.34 to +3.06) |    +5.76 (+1.80 to +9.71) | none                                      |

### Test against C3, scored once

| Folder                            | Routing | Wrong actions |  Hit@3 | General Hit@3 |           Routing Δ pts |               Hit@3 Δ pts | Shortfalls vs C3                          |
| --------------------------------- | ------: | ------------: | -----: | ------------: | ----------------------: | ------------------------: | ----------------------------------------- |
| C3 (control)                      |  19.86% |            10 | 65.61% |        61.70% |                         |                           |                                           |
| v16k-d32-pca-start-f32            |  16.67% |            12 | 49.10% |        49.65% |  -3.20 (-5.48 to -0.91) | -16.52 (-20.59 to -12.67) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-pca-start-int8-row       |  16.67% |            12 | 48.87% |        49.65% |  -3.20 (-5.48 to -0.91) | -16.74 (-20.81 to -12.90) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-teacher-start-f32        |  15.53% |            15 | 38.69% |        37.59% |  -4.34 (-7.99 to -0.68) | -26.92 (-31.90 to -21.95) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-teacher-start-int8-row   |  15.53% |            15 | 38.69% |        36.88% |  -4.34 (-7.99 to -0.68) | -26.92 (-31.90 to -21.95) | routing_accuracy, hit_at_3, wrong_actions |
| v8k-d64-copied-start-f32          |  19.63% |            11 | 63.57% |        50.35% |  -0.23 (-1.37 to +0.91) |    -2.04 (-3.62 to -0.45) | wrong_actions                             |
| v8k-d64-copied-start-int8-row     |  19.63% |            11 | 63.35% |        50.35% |  -0.23 (-1.37 to +0.91) |    -2.26 (-4.07 to -0.68) | wrong_actions                             |
| v16k-d64-copied-start-f32         |  19.86% |            10 | 65.61% |        60.99% |  +0.00 (+0.00 to +0.00) |    +0.00 (-0.90 to +0.90) | none                                      |
| v16k-d64-copied-start-int8-row    |  19.86% |            10 | 65.84% |        59.57% |  +0.00 (+0.00 to +0.00) |    +0.23 (-0.68 to +1.36) | none                                      |
| v8k-d128-widened-start-f32        |  20.78% |            13 | 67.42% |        51.06% |  +0.91 (-1.83 to +3.65) |    +1.81 (-1.36 to +4.75) | wrong_actions                             |
| v8k-d128-widened-start-int8-row   |  20.78% |            14 | 66.97% |        51.06% |  +0.91 (-1.83 to +3.65) |    +1.36 (-1.58 to +4.30) | wrong_actions                             |
| v16k-d32-pca-trained-f32          |  12.56% |            18 | 49.55% |        47.52% | -7.31 (-10.27 to -4.57) | -16.06 (-19.91 to -12.22) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-pca-trained-int8-row     |  12.56% |            18 | 49.10% |        46.81% | -7.31 (-10.27 to -4.57) | -16.52 (-20.59 to -12.67) | routing_accuracy, hit_at_3, wrong_actions |
| v16k-d32-teacher-trained-f32      |  13.01% |             6 | 39.59% |        39.01% | -6.85 (-10.50 to -3.20) | -26.02 (-30.77 to -21.27) | routing_accuracy, hit_at_3                |
| v16k-d32-teacher-trained-int8-row |  13.01% |             7 | 39.37% |        39.01% | -6.85 (-10.50 to -3.20) | -26.24 (-31.00 to -21.49) | routing_accuracy, hit_at_3                |
| v8k-d64-copied-trained-f32        |  17.35% |            11 | 64.25% |        48.94% |  -2.51 (-4.79 to -0.23) |    -1.36 (-4.07 to +1.36) | routing_accuracy, wrong_actions           |
| v8k-d64-copied-trained-int8-row   |  17.12% |            11 | 64.48% |        48.94% |  -2.74 (-5.25 to -0.46) |    -1.13 (-3.85 to +1.58) | routing_accuracy, wrong_actions           |
| v16k-d64-copied-trained-f32       |  17.35% |            20 | 65.38% |        62.41% |  -2.51 (-4.34 to -0.91) |    -0.23 (-2.71 to +2.26) | routing_accuracy, wrong_actions           |
| v16k-d64-copied-trained-int8-row  |  17.12% |            20 | 65.38% |        62.41% |  -2.74 (-4.57 to -1.14) |    -0.23 (-2.71 to +2.26) | routing_accuracy, wrong_actions           |
| v8k-d128-widened-trained-f32      |  21.23% |            14 | 68.55% |        54.61% |  +1.37 (-1.60 to +4.34) |    +2.94 (-0.23 to +6.11) | wrong_actions                             |
| v8k-d128-widened-trained-int8-row |  21.23% |            12 | 68.55% |        54.61% |  +1.37 (-1.60 to +4.34) |    +2.94 (-0.23 to +6.11) | wrong_actions                             |

### Width, vocabulary and shape

Every row is A minus B at INT8 per row on the same cases. **Width** compares one
vocabulary at two widths, **vocabulary** compares 8,000 and 16,000 entries at
width 64, and **shape** compares the two shapes of a budget.

On validation:

| Effect     | Rows    | A                        | B                       |  Routing Δ pts (A − B) |       Hit@3 Δ pts (A − B) | Wrong actions A / B |
| ---------- | ------- | ------------------------ | ----------------------- | ---------------------: | ------------------------: | ------------------: |
| width      | start   | v16k-d32-pca-start       | v16k-d64-copied-start   | -5.16 (-7.65 to -2.68) | -22.30 (-27.70 to -16.91) |             10 / 10 |
| width      | start   | v16k-d32-teacher-start   | v16k-d64-copied-start   | -3.25 (-6.50 to +0.00) | -35.25 (-41.73 to -28.78) |             30 / 10 |
| width      | start   | v8k-d128-widened-start   | v8k-d64-copied-start    | +3.06 (+0.96 to +5.16) |    +1.80 (-1.80 to +5.40) |               6 / 8 |
| vocabulary | start   | v8k-d64-copied-start     | v16k-d64-copied-start   | -0.19 (-0.96 to +0.57) |    -0.36 (-2.88 to +1.80) |              8 / 10 |
| shape      | start   | v16k-d32-pca-start       | v8k-d64-copied-start    | -4.97 (-7.46 to -2.49) | -21.94 (-27.34 to -16.55) |              10 / 8 |
| shape      | start   | v16k-d32-teacher-start   | v8k-d64-copied-start    | -3.06 (-6.31 to +0.19) | -34.89 (-41.37 to -28.42) |              30 / 8 |
| shape      | start   | v8k-d128-widened-start   | v16k-d64-copied-start   | +2.87 (+0.76 to +4.97) |    +1.44 (-2.16 to +5.04) |              6 / 10 |
| width      | trained | v16k-d32-pca-trained     | v16k-d64-copied-trained | -4.97 (-7.27 to -2.68) | -16.19 (-21.22 to -11.51) |              9 / 17 |
| width      | trained | v16k-d32-teacher-trained | v16k-d64-copied-trained | -5.35 (-8.22 to -2.49) | -33.81 (-40.29 to -27.70) |             16 / 17 |
| width      | trained | v8k-d128-widened-trained | v8k-d64-copied-trained  | +2.10 (+0.19 to +4.02) |    +5.40 (+1.80 to +8.99) |              9 / 11 |
| vocabulary | trained | v8k-d64-copied-trained   | v16k-d64-copied-trained | +0.19 (-0.57 to +1.15) |    +0.00 (-2.16 to +2.16) |             11 / 17 |
| shape      | trained | v16k-d32-pca-trained     | v8k-d64-copied-trained  | -5.16 (-7.46 to -2.87) | -16.19 (-21.22 to -11.51) |              9 / 11 |
| shape      | trained | v16k-d32-teacher-trained | v8k-d64-copied-trained  | -5.54 (-8.41 to -2.68) | -33.81 (-40.29 to -27.70) |             16 / 11 |
| shape      | trained | v8k-d128-widened-trained | v16k-d64-copied-trained | +2.29 (+0.38 to +4.21) |    +5.40 (+1.44 to +8.99) |              9 / 17 |

On test:

| Effect     | Rows    | A                        | B                       |  Routing Δ pts (A − B) |       Hit@3 Δ pts (A − B) | Wrong actions A / B |
| ---------- | ------- | ------------------------ | ----------------------- | ---------------------: | ------------------------: | ------------------: |
| width      | start   | v16k-d32-pca-start       | v16k-d64-copied-start   | -3.20 (-5.48 to -0.91) | -16.97 (-20.82 to -13.12) |             12 / 10 |
| width      | start   | v16k-d32-teacher-start   | v16k-d64-copied-start   | -4.34 (-7.99 to -0.68) | -27.15 (-31.90 to -22.17) |             15 / 10 |
| width      | start   | v8k-d128-widened-start   | v8k-d64-copied-start    | +1.14 (-1.37 to +3.65) |    +3.62 (+0.68 to +6.56) |             14 / 11 |
| vocabulary | start   | v8k-d64-copied-start     | v16k-d64-copied-start   | -0.23 (-1.37 to +0.91) |    -2.49 (-4.52 to -0.68) |             11 / 10 |
| shape      | start   | v16k-d32-pca-start       | v8k-d64-copied-start    | -2.97 (-5.48 to -0.68) | -14.48 (-18.33 to -10.63) |             12 / 11 |
| shape      | start   | v16k-d32-teacher-start   | v8k-d64-copied-start    | -4.11 (-7.76 to -0.46) | -24.66 (-29.64 to -19.46) |             15 / 11 |
| shape      | start   | v8k-d128-widened-start   | v16k-d64-copied-start   | +0.91 (-1.83 to +3.65) |    +1.13 (-1.81 to +4.07) |             14 / 10 |
| width      | trained | v16k-d32-pca-trained     | v16k-d64-copied-trained | -4.57 (-7.08 to -2.05) | -16.29 (-20.36 to -12.22) |             18 / 20 |
| width      | trained | v16k-d32-teacher-trained | v16k-d64-copied-trained | -4.11 (-7.76 to -0.68) | -26.02 (-31.00 to -21.04) |              7 / 20 |
| width      | trained | v8k-d128-widened-trained | v8k-d64-copied-trained  | +4.11 (+1.83 to +6.62) |    +4.07 (+1.13 to +7.01) |             12 / 11 |
| vocabulary | trained | v8k-d64-copied-trained   | v16k-d64-copied-trained | +0.00 (-1.60 to +1.60) |    -0.90 (-2.94 to +1.13) |             11 / 20 |
| shape      | trained | v16k-d32-pca-trained     | v8k-d64-copied-trained  | -4.57 (-7.08 to -2.05) | -15.38 (-19.46 to -11.31) |             18 / 11 |
| shape      | trained | v16k-d32-teacher-trained | v8k-d64-copied-trained  | -4.11 (-7.53 to -0.68) | -25.11 (-30.09 to -19.91) |              7 / 11 |
| shape      | trained | v8k-d128-widened-trained | v16k-d64-copied-trained | +4.11 (+1.37 to +6.85) |    +3.17 (+0.00 to +6.56) |             12 / 20 |

### Precision

INT8 per row against F32 of the same candidate. On validation the largest
difference is 0.19 points of routing, 0.72 points of Hit@3 and one wrong action.
On test it is 0.23 points, 0.45 points and two wrong actions.

| Candidate                | Routing Δ pts (INT8 − F32) | Hit@3 Δ pts (INT8 − F32) | Wrong actions F32 → INT8 |
| ------------------------ | -------------------------: | -----------------------: | -----------------------: |
| v16k-d32-pca-start       |     -0.19 (-0.57 to +0.00) |   +0.00 (+0.00 to +0.00) |                  11 → 10 |
| v16k-d32-teacher-start   |     +0.00 (-0.57 to +0.57) |   +0.72 (+0.00 to +1.80) |                  30 → 30 |
| v8k-d64-copied-start     |     +0.00 (+0.00 to +0.00) |   +0.00 (-1.08 to +1.08) |                    8 → 8 |
| v16k-d64-copied-start    |     +0.00 (+0.00 to +0.00) |   +0.00 (+0.00 to +0.00) |                  10 → 10 |
| v8k-d128-widened-start   |     +0.19 (+0.00 to +0.57) |   +0.00 (+0.00 to +0.00) |                    6 → 6 |
| v16k-d32-pca-trained     |     +0.00 (+0.00 to +0.00) |   +0.00 (+0.00 to +0.00) |                    9 → 9 |
| v16k-d32-teacher-trained |     +0.00 (+0.00 to +0.00) |   +0.36 (+0.00 to +1.08) |                  16 → 16 |
| v8k-d64-copied-trained   |     -0.19 (-0.57 to +0.00) |   +0.00 (+0.00 to +0.00) |                  12 → 11 |
| v16k-d64-copied-trained  |     +0.00 (+0.00 to +0.00) |   +0.00 (+0.00 to +0.00) |                  18 → 17 |
| v8k-d128-widened-trained |     +0.19 (+0.00 to +0.57) |   +0.00 (+0.00 to +0.00) |                    8 → 9 |

| Candidate                | Routing Δ pts (INT8 − F32) | Hit@3 Δ pts (INT8 − F32) | Wrong actions F32 → INT8 |
| ------------------------ | -------------------------: | -----------------------: | -----------------------: |
| v16k-d32-pca-start       |     +0.00 (+0.00 to +0.00) |   -0.23 (-0.68 to +0.00) |                  12 → 12 |
| v16k-d32-teacher-start   |     +0.00 (+0.00 to +0.00) |   +0.00 (+0.00 to +0.00) |                  15 → 15 |
| v8k-d64-copied-start     |     +0.00 (+0.00 to +0.00) |   -0.23 (-0.68 to +0.00) |                  11 → 11 |
| v16k-d64-copied-start    |     +0.00 (+0.00 to +0.00) |   +0.23 (+0.00 to +0.68) |                  10 → 10 |
| v8k-d128-widened-start   |     +0.00 (+0.00 to +0.00) |   -0.45 (-1.13 to +0.00) |                  13 → 14 |
| v16k-d32-pca-trained     |     +0.00 (+0.00 to +0.00) |   -0.45 (-1.13 to +0.00) |                  18 → 18 |
| v16k-d32-teacher-trained |     +0.00 (+0.00 to +0.00) |   -0.23 (-0.68 to +0.00) |                    6 → 7 |
| v8k-d64-copied-trained   |     -0.23 (-0.68 to +0.00) |   +0.23 (+0.00 to +0.68) |                  11 → 11 |
| v16k-d64-copied-trained  |     -0.23 (-0.68 to +0.00) |   +0.00 (+0.00 to +0.00) |                  20 → 20 |
| v8k-d128-widened-trained |     +0.00 (+0.00 to +0.00) |   +0.00 (+0.00 to +0.00) |                  14 → 12 |

### Training

Trained against untrained rows of the same start, at INT8 per row.

| Start            | Routing Δ pts (trained − start) | Hit@3 Δ pts (trained − start) | Wrong actions start → trained |
| ---------------- | ------------------------------: | ----------------------------: | ----------------------------: |
| v16k-d32-pca     |          -0.96 (-2.68 to +0.76) |       +6.83 (+2.88 to +10.79) |                        10 → 9 |
| v16k-d32-teacher |          -3.25 (-5.35 to -1.34) |        +2.16 (-1.44 to +5.76) |                       30 → 16 |
| v8k-d64-copied   |          -0.76 (-2.87 to +1.34) |        +1.08 (-2.52 to +4.68) |                        8 → 11 |
| v16k-d64-copied  |          -1.15 (-3.25 to +0.76) |        +0.72 (-2.88 to +4.68) |                       10 → 17 |
| v8k-d128-widened |          -1.72 (-3.82 to +0.38) |        +4.68 (+1.08 to +8.27) |                         6 → 9 |

| Start            | Routing Δ pts (trained − start) | Hit@3 Δ pts (trained − start) | Wrong actions start → trained |
| ---------------- | ------------------------------: | ----------------------------: | ----------------------------: |
| v16k-d32-pca     |          -4.11 (-6.39 to -2.05) |        +0.23 (-2.26 to +2.71) |                       12 → 18 |
| v16k-d32-teacher |          -2.51 (-4.79 to -0.23) |        +0.68 (-2.04 to +3.39) |                        15 → 7 |
| v8k-d64-copied   |          -2.51 (-4.57 to -0.46) |        +1.13 (-1.36 to +3.62) |                       11 → 11 |
| v16k-d64-copied  |          -2.74 (-4.57 to -1.14) |        -0.45 (-2.71 to +1.81) |                       10 → 20 |
| v8k-d128-widened |          +0.46 (-1.83 to +2.74) |        +1.58 (-0.90 to +4.07) |                       14 → 12 |

### Subsets

Scores on the subsets of the held-out cases (the number of cases is in
parentheses) for the representatives at INT8 per row. The routing score is low on
these subsets for C3 too.

| Folder                   | identifiers routing | identifiers Hit@3 | reserved_documents routing | reserved_documents Hit@3 | unseen_names routing | unseen_names Hit@3 |
| ------------------------ | ------------------- | ----------------- | -------------------------- | ------------------------ | -------------------- | ------------------ |
| C3                       | 50% (4)             | 100% (3)          | n/a                        | n/a                      | n/a                  | n/a                |
| v16k-d32-pca-trained     | 0% (4)              | 67% (3)           | n/a                        | n/a                      | n/a                  | n/a                |
| v16k-d64-copied-start    | 50% (4)             | 100% (3)          | n/a                        | n/a                      | n/a                  | n/a                |
| v8k-d128-widened-trained | 75% (4)             | 100% (3)          | n/a                        | n/a                      | n/a                  | n/a                |
| v8k-d64-copied-start     | 0% (4)              | 100% (3)          | n/a                        | n/a                      | n/a                  | n/a                |

| Folder                   | identifiers routing | identifiers Hit@3 | reserved_documents routing | reserved_documents Hit@3 | unseen_names routing | unseen_names Hit@3 |
| ------------------------ | ------------------- | ----------------- | -------------------------- | ------------------------ | -------------------- | ------------------ |
| C3                       | 5% (43)             | 100% (3)          | n/a                        | 71% (93)                 | 5% (150)             | n/a                |
| v16k-d32-pca-trained     | 0% (43)             | 33% (3)           | n/a                        | 54% (93)                 | 0% (150)             | n/a                |
| v16k-d64-copied-start    | 5% (43)             | 100% (3)          | n/a                        | 72% (93)                 | 5% (150)             | n/a                |
| v8k-d128-widened-trained | 2% (43)             | 100% (3)          | n/a                        | 69% (93)                 | 7% (150)             | n/a                |
| v8k-d64-copied-start     | 5% (43)             | 100% (3)          | n/a                        | 70% (93)                 | 6% (150)             | n/a                |

### Bytes

| Shape    | Representative           | F32 packed | INT8 table | INT8 scales | Vocabulary | INT8 packed | vs ceiling (500K 1,000,000, 1M 1,500,000) |
| -------- | ------------------------ | ---------: | ---------: | ----------: | ---------: | ----------: | ----------------------------------------- |
| v16k-d32 | v16k-d32-pca-trained     |  2,296,616 |    512,000 |      64,000 |    248,549 |     824,616 | within                                    |
| v16k-d64 | v16k-d64-copied-start    |  4,344,616 |  1,024,000 |      64,000 |    248,549 |   1,336,616 | within                                    |
| v8k-d128 | v8k-d128-widened-trained |  4,218,244 |  1,024,000 |      32,000 |    122,179 |   1,178,244 | within                                    |
| v8k-d64  | v8k-d64-copied-start     |  2,170,244 |    512,000 |      32,000 |    122,179 |     666,244 | within                                    |

### Board

| Run | Variant                | Firmware bytes | Peak heap | Stack used | Search cold / warm µs | Turn cold / warm µs | Warmed search allocations | Search / turn passed | Fixture max abs difference | Board misses           |
| --: | ---------------------- | -------------: | --------: | ---------: | --------------------: | ------------------: | ------------------------: | -------------------: | -------------------------: | ---------------------- |
|   1 | usem-d64-f32           |      4,563,200 |      4000 |       4176 |            1274 / 580 |         2006 / 2967 |                         0 |              11 / 12 |                            | none                   |
|   2 | usem-v16k-d32-f32      |      2,526,496 |      2848 |       4144 |            1071 / 416 |         2014 / 2840 |                         0 |              10 / 12 |                   5.96e-08 | none                   |
|   3 | usem-v16k-d32-int8-row |      1,085,536 |      2848 |       4144 |             979 / 388 |         2007 / 2776 |                         0 |              10 / 12 |                   5.96e-08 | none                   |
|   4 | usem-v8k-d64-f32       |      2,395,424 |      4000 |       4144 |            1262 / 552 |         2020 / 3009 |                         0 |              10 / 12 |                   5.96e-08 | none                   |
|   5 | usem-v8k-d64-int8-row  |        889,136 |      4000 |       4144 |            1002 / 514 |         2013 / 2957 |                         0 |              10 / 12 |                   8.94e-08 | none                   |
|   6 | usem-v16k-d64-f32      |      4,566,832 |      4000 |       4144 |            1279 / 590 |         2037 / 3034 |                         0 |              11 / 12 |                   5.96e-08 | none                   |
|   7 | usem-v16k-d64-int8-row |      1,609,824 |      4000 |       4144 |            1100 / 516 |         2010 / 2960 |                         0 |              11 / 12 |                   8.94e-08 | none                   |
|   8 | usem-v8k-d128-f32      |      4,492,576 |      6608 |       4144 |            1804 / 964 |         2012 / 3414 |                         0 |              11 / 12 |                   5.96e-08 | warm_search, peak_heap |
|   9 | usem-v8k-d128-int8-row |      1,413,216 |      6608 |       4144 |            1269 / 775 |         2009 / 3329 |                         0 |              11 / 12 |                   5.96e-08 | warm_search, peak_heap |
|  10 | usem-d64-f32           |      4,563,200 |      4000 |       4176 |            1274 / 580 |         2006 / 2967 |                         0 |              11 / 12 |                            | none                   |

Run 10 repeats run 1 to the microsecond, so the session did not drift. The
reference limits are 725 µs (warm search), 3,708 µs (warm turn), 5,024 bytes (peak
heap) and 5,200 bytes (stack). The firmware bytes of an INT8 per row image are
the packed bytes plus the program, and `v16k-d64` and `v8k-d128` need 1,609,824
and 1,413,216 bytes. The failing board cases are the same one search case of the
baseline (`motor-overheat`, ranking) on every run, plus `bearing-replace` on
`v16k-d32` and `off-topic` on `v8k-d64`.

### Identity and stale models

The host tests of the bench crate (`just test_bench`) check two things on the
trained and untrained `v8k-d64` INT8 images, which have the same vocabulary and
width:

- An index built with one is refused by an agent with the other
  (`AgentError::ModelMismatch`). A stale index fails compatibility.
- A prototype embedded with the untrained model is **accepted** by
  `SemanticClassifier::add_prototype` of the trained one, because a stored
  prototype has a length and no model identity. A stale head passes. This is a gap
  in esp-agent, recorded here and drafted as an issue for approval.

All 20 packed images embed their reference vectors on the host within 8.94e-8 of
the exported rows, and every shape build on the board matches the host vectors
within 8.94e-8 (see the fixture column above). Both are far under the 1e-5
tolerance.

### Failure cases

Cases that each recommended shape loses against C3 at INT8 per row, and cases it
gains. On test:

| Budget | Recommended           | Metric           | Lost to C3 | Gained over C3 | Examples lost                                                                                                                                                                                                                |
| ------ | --------------------- | ---------------- | ---------: | -------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1m     | v16k-d64-copied-start | routing_accuracy |          0 |              0 | none                                                                                                                                                                                                                         |
| 1m     | v16k-d64-copied-start | wrong_actions    |          0 |              0 | none                                                                                                                                                                                                                         |
| 1m     | v16k-d64-copied-start | hit_at_3         |          2 |              3 | “Should I enable CONFIG_BUILD_WITH_TFM in my application's prj.conf or ”; “QUIC buffer sizing for a dual-stack Zephyr edge gateway with four clie”                                                                           |
| 500k   | v8k-d64-copied-start  | routing_accuracy |          4 |              3 | “conveyor east has been oiled, keep a record”; “olly order one coffee to starbucks coffee shop”; “order one coffee to starbucks coffee shop”                                                                                 |
| 500k   | v8k-d64-copied-start  | wrong_actions    |          2 |              1 | “is it going to rain on the loading dock”; “find the latest article from chris hedges on truthdig”                                                                                                                           |
| 500k   | v8k-d64-copied-start  | hit_at_3         |         12 |              2 | “Why does the ESP-IDF partition table generator now reject an app parti”; “How does Zephyr's QUIC stack decide how large outgoing packets can be ”; “How do I set up a workspace and fetch the ROS 2 sources for a Pixi bas” |

On validation:

| Budget | Recommended           | Metric           | Lost to C3 | Gained over C3 | Examples lost                                                                                                                                                                                                                |
| ------ | --------------------- | ---------------- | ---------: | -------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1m     | v16k-d64-copied-start | routing_accuracy |          1 |              0 | “order one coffee from nearest coffee shop”                                                                                                                                                                                  |
| 1m     | v16k-d64-copied-start | wrong_actions    |          0 |              0 | none                                                                                                                                                                                                                         |
| 1m     | v16k-d64-copied-start | hit_at_3         |          1 |              0 | “How do I publish a Twist to cmd_vel using data stored in a YAML file?”                                                                                                                                                      |
| 500k   | v8k-d64-copied-start  | routing_accuracy |          4 |              2 | “make the RS485 line run at 9600”; “make the RS485 line run at 19200”; “i fancy some coffee now”                                                                                                                             |
| 500k   | v8k-d64-copied-start  | wrong_actions    |          1 |              3 | “weather boston ma”                                                                                                                                                                                                          |
| 500k   | v8k-d64-copied-start  | hit_at_3         |          6 |              4 | “What does RMS current actually mean and why is it based on the square ”; “How are Arduino-style expansion headers described in devicetree so GPI”; “How does a PID controller output respond when the error keeps ramping ” |

### Missing measurements

- One seed, one start per shape except 16,000 × 32, one board and one run per
  build.
- The F32 builds ran on the board, but energy is unmeasured.
- The prototype gap was tested on the host and not on the board.
- General English is reported and gates nothing.
- Test scores of the copied rows were already known from #86.

## Discussion

**Verdict.**

| Budget | Verdict   | Shape    | Candidate             | Size-matched control     | Test shortfalls | Control test shortfalls                   |
| ------ | --------- | -------- | --------------------- | ------------------------ | --------------- | ----------------------------------------- |
| 1m     | recommend | v16k-d64 | v16k-d64-copied-start | v8k-d128-widened-trained | none            | wrong_actions                             |
| 500k   | recommend | v8k-d64  | v8k-d64-copied-start  | v16k-d32-pca-trained     | wrong_actions   | routing_accuracy, hit_at_3, wrong_actions |

**500K.** 8,000 × 64 with the copied rows is the recommendation: it meets every
validation limit (18.74% routing, 8 wrong actions, 62.23% Hit@3 against 19.12%,
10 and 62.95% for C3), every board limit, and packs into 666,244 bytes (within the
1,000,000 byte ceiling). On test it makes 11 wrong actions against 10 and loses 2.26 points of
Hit@3 (−4.07 to −0.68). We keep the choice, as decided, and list the miss as an
open release question for #89. 16,000 × 32 is blocked. The best of its four
candidates, trained PCA rows, has 12.81% routing and 47.12% Hit@3 on validation,
against floors of 18.16% and 59.95%, and the other three rank lower under the rule. Its packed size is
under the 1,000,000 byte ceiling (824,616 bytes) and it fits the board (388 µs warm search at INT8, 2,848
bytes of peak heap), so the blocker is quality alone.

**1M.** 16,000 × 64 with the copied rows meets every limit on both splits (test:
19.86% routing, 10 wrong actions, 65.84% Hit@3 against 19.86%, 10 and 65.61%) and
every board limit. Its packed size is 1,336,616 bytes, which is within the
1,500,000 byte ceiling that the maintainer set for 1M on 2026-12-12 (it is above the
1,000,000 bytes of the first goal). 8,000 × 128 trained has the best validation retrieval, +5.76 points
of Hit@3 over C3 (+1.80 to +9.71), and it also has the best test retrieval
(68.55%), but its wrong actions are 12 on test and it misses two board limits:
6,608 bytes of peak heap against 5,024, and 775 µs per warm search against 725
(964 µs at F32). The size-matched control is therefore a better retriever that does
not fit the board envelope of this study.

**Width.** The effect depends on the vocabulary. Halving 16,000 × 64 to 32
columns costs 22.30 points of Hit@3 with PCA (−27.70 to −16.91) and 35.25 points
with teacher rows on validation. Doubling 8,000 × 64 to 128 columns gains 5.40
points when trained (+1.80 to +8.99) and 1.80 points untrained, whose interval
includes zero. Width 128 also raises the peak heap by 2,608 bytes. Width below 64
loses the search, and width above 64 gains a little at a clear cost on the board.

**Vocabulary.** At width 64, 8,000 and 16,000 entries are within noise on
validation (−0.19 points of routing, −0.36 points of Hit@3). On test the 8,000
entry vocabulary loses 2.49 points of Hit@3 (−4.52 to −0.68). That is the cost of
saving 670,372 bytes of packed size, and it agrees with #86.

**Precision.** INT8 per row is free at every shape: the largest change is 0.23
points of routing and 0.72 points of Hit@3, and the wrong actions move by at most
two cases. It also makes the images 2.8 to 3.6 times smaller than F32, which is
why the 500K shapes fit.

**Training.** Training did not help the shapes that were chosen. At width 64 it
raised wrong actions on validation (8 to 11 for 8,000 entries, 10 to 17 for 16,000
entries; on test 11 to 11 and 10 to 20) and lowered routing, as in #117. It helped
retrieval where the start was weak or new: +6.83 points of Hit@3 for the PCA rows
and +4.68 for the widened rows on validation. It cut the wrong actions of the
teacher rows from 30 to 16 on validation, which still fails. Only trained
8,000 × 128 pairs the retrieval gain with wrong actions near C3. A single recipe
and one seed cannot say more.

**Starts.** Teacher rows at width 32 are far worse than the PCA projection of the
64 trained columns (27.34% against 40.29% Hit@3 on validation at INT8), and make
30 wrong actions untrained. The PCA start is the better 16,000 × 32 start, and it
is still not usable.

**Release ceiling.** The model card of the Lab model was published before this
decision, so its "above" marks for 16,000 × 64 and 8,000 × 128 refer to the first
1,000,000 byte goal. The ceiling is 1,000,000 bytes for 500K and 1,500,000 bytes
for 1M (maintainer, 2026-12-12). All four representatives are within the ceiling
of their budget. Before this decision, `v16k-d64-copied-start` (1,336,616 bytes)
and `v8k-d128-widened-trained` (1,178,244 bytes) were above 1,000,000 bytes.
For firmware that needs less flash than 1M, 8,000 × 64 packs into 666,244 bytes.

**Prototype gap.** An index is refused when it was built with another model of
equal width, and a prototype is not. Any firmware that keeps stored prototypes
across a model update can classify with stale vectors and no error. The proposed
fix is a model identity on prototypes, which is out of scope here.

**Limits of the evidence.** One seed, one recipe, one board, and small splits:
the paired intervals above are wide, and a difference of one case is not
evidence. The test score of the copied rows was already known from #86, so the
choice of untrained rows was not blind to it, although the rules were fixed and
the selection was written before test was scored. The starts differ between
widths.

## References

- [veeso/esp-agent#87][i87]: this study.
- [veeso/esp-agent#84][i84] and its [report][r84]: narrowing without retraining.
- [veeso/esp-agent#85][i85] and its [report][r85]: precision.
- [veeso/esp-agent#86][i86] and its [report][r86]: vocabulary sizes.
- [veeso/esp-agent#117][i117] and its [report][r117]: retraining 4,000 entries.
- [veeso/esp-agent#88][i88] and its [report][r88]: the reference model.
- [veeso/esp-agent#89][i89]: release candidates.
- [veeso/esp-agent#111][i111]: the umbrella issue.

[i84]: https://github.com/veeso/esp-agent/issues/84
[i85]: https://github.com/veeso/esp-agent/issues/85
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i89]: https://github.com/veeso/esp-agent/issues/89
[i111]: https://github.com/veeso/esp-agent/issues/111
[i117]: https://github.com/veeso/esp-agent/issues/117
[lab]: https://huggingface.co/veeso/usem-lab-embedded-en-shapes/tree/19451c248ed74978849663fb57ddebd38309e7f7
[lab86]: https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/tree/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967
[ref]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
[teacher]: https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
[r84]: 2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md
[r85]: 2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md
[r86]: 2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md
[r88]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
[r117]: 2026-12-12-test-whether-retraining-makes-a-4000-entry-vocabulary-usable.md
