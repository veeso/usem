<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Test whether retraining makes a 4,000 entry vocabulary usable

## Abstract

The 4,000 entry vocabulary packs into 331,820 bytes at width 64, a quarter of
the 16,000 entry reference ("C3"), but with rows copied from C3 it fails the
quality limits on validation and test. We asked whether retraining the rows
makes it usable. We trained 4,000 × 128 (rows widened with teacher columns),
the 8,000 × 64 control and, as a diagnostic, 4,000 × 64, all with one recipe that
puts the negative commands in the loss. The recipe was chosen on validation
over a grid of 12 recipes, and test was scored once. **The 4,000 entry
vocabulary is dropped.** Trained 4,000 × 128 (587,820 bytes packed as INT8 with
one scale per row) makes 19 wrong actions on validation against 10 for C3, and
misses the routing limit. It does not clearly beat trained 8,000 × 64. On test it
gains 3.6 points of manual Hit@3 over C3, but still makes 21 wrong actions. It
also misses two board limits on the ESP32-S3: peak heap and warm search
latency. Negative commands in the loss did not lower wrong actions compared
with the C3 recipe at the chosen rate and epochs, and training did not improve the
copied 8,000 × 64 rows.

## Introduction

The [#86 report][r86] found that 4,000 entries make 31 to 33 wrong actions on
validation against 10 for C3, because the rows were copied and never trained
for this vocabulary. [veeso/esp-agent#117][i117] asks whether retraining
changes that, so that [#87][i87] can compare 4,000 × 128 with real results.
In [#88][r88] training barely moved the rows, and a stronger recipe raised
routing but also wrong actions. So the recipe here controls wrong actions
first, by putting the negative commands of the train split in the loss.

The maintainer decided on 2026-12-11:

- Width 128 starts from the 64 columns of `v4k-f32` plus 64 columns distilled
  from the teacher. No other initialization is tried.
- "Clearly beats" means, on validation with INT8 per row, no more wrong actions
  than trained 8,000 × 64, routing at most 1 point below it and Hit@3 at least
  1 point above it.
- 4,000 × 64 is trained too, as a diagnostic that separates training from
  width. It takes no part in choosing the recipe or in the decision.
- The ESP32-S3 may be used. Nothing is pushed to esp-agent.
- Whatever the outcome, this report is written and the Lab model is published.

## Methods

### Pinned inputs

| Input        | Revision                                                                                                                                                              |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Control (C3) | folder `c3-embedded-adapted` of [`veeso/usem-lab-potion-2m-embedded-en`][ref] at `24153ed1a280396342271b3163d1174b1764e4cb`, F32                                      |
| Start rows   | folders `v4k-f32` and `v8k-f32` of [`veeso/usem-lab-embedded-en-vocab-size`][lab86] at `b9d9351b6186e4a582987ccdb2e5b6f9d83c2967`, refused unless their SHA-256 match |
| Teacher      | [`BAAI/bge-base-en-v1.5`][teacher] at `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`                                                                                      |
| Split        | [`veeso/usem-lab-en-splits`][split] at `fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`. Training reads `train` only. General English (SQuAD) is reported only              |
| Packer       | `esp-agent-pack` of esp-agent at `8751e222e8eded566dcaddad3de1f202eeb8cd72`                                                                                           |
| Output       | [`veeso/usem-lab-embedded-en-4k-retrain`][lab] at `713eb55dc673f71886d91442bda8835435b45608`, `manifest.json` lists the SHA-256 of every file                         |

### Shapes and widening

Three shapes, each with its source tokenizer: `v4k-d128`, `v8k-d64` (the control)
and `v4k-d64` (the diagnostic). `v4k-d128` keeps the 64 copied columns and adds 64
columns that the teacher distills with the PCA and SIF weighting of the C3
distillation. The added block is scaled by 13.171 to the mean row
norm of the copied block, and the added columns of the five special tokens are
zero. A unit test pins both. Each shape is exported as F32 and as INT8 with one
scale per row, whose `model.safetensors` holds the decoded rows, which score as
the stored bytes do.

### Recipe and grid

Training is the C3 fine-tuning (`MultipleNegativesRankingLoss`, batch 2,048,
seed 42, CPU) with the train negative commands (3,394 records) in the loss in
one of two ways:

- **triplet:** each training pair gets one train negative, picked by a stable
  hash, as a hard negative.
- **margin:** a `ContrastiveLoss` pushes pairs of a train negative and a train
  command below the routing threshold, at cosine distance 1 − 0.2 = 0.8.

The grid, fixed before training, is mode (triplet or margin) × rate (0.05, 0.2,
1.0) × epochs (1, 3), which is 12 recipes. The six rate and epoch pairs also ran
with the C3 recipe (`none`) as a logged reference that can never be chosen.

### Choice, limits and stop rule

All of these were fixed before training.

- **Choice** on validation with INT8 per row. A recipe qualifies when `v4k-d128`
  and `v8k-d64` each make at most as many wrong actions as C3. Among qualifying
  recipes, take the highest mean of routing and Hit@3 over the two shapes. If
  none qualifies, take the lowest worst-case wrong actions, then the highest
  mean. Ties go to the lower rate, then fewer epochs, then triplet.
- **Limits:** routing and Hit@3 above 0.95 × C3 with at most 3 points of loss
  for `v4k-d128` and `v8k-d64`, and 5 points for `v4k-d64`. No shape may make more
  wrong actions than C3.
- **Stop rule:** keep 4,000 entries only if `v4k-d128-int8-row` has (1) no
  shortfall on validation, (2) clearly beats `v8k-d64-int8-row` on validation,
  and (3) has no shortfall on test. Otherwise drop it, and the first rule that
  failed is the measured blocker. Test is scored once, after the choice and the
  validation verdict were written down.
- **Board limits**, as in #86: in the same session as `usem-d64-f32`, warm
  search and warm turn at most 1.25 times its value, peak heap and stack at most
  its value plus 1,024 bytes, and zero allocations on a warmed search.

### Board

One ESP32-S3 (240 MHz, no PSRAM) ran the `baseline` firmware of each model in
the release profile, in one session and in this order: `usem-d64-f32`,
`usem-d64-int8-row`, `usem-v8k-int8-row` (copied rows, #86), `usem-v4k-d128-int8-row`,
`usem-v8k-d64-int8-row`, `usem-v4k-d64-int8-row` and `usem-d64-f32` again for
drift. The builds come from commit `7361936` of the local esp-agent branch
`bench-117`, which is not pushed.

### Reproduction

```sh
just fetch_model experiments/usem-lab-potion-2m-embedded-en
just fetch_model experiments/usem-lab-en-splits
just fetch_model experiments/usem-lab-embedded-en-vocab-size
SCRATCH="$(mktemp -d)"
just usem_embedded retrain-sweep \
  --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted \
  --vocab-lab experiments/usem-lab-embedded-en-vocab-size \
  --dataset experiments/usem-lab-en-splits --out "$SCRATCH/lab"
for split in validation test; do
  just usem_embedded score-retrain \
    --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted \
    --lab "$SCRATCH/lab" --dataset experiments/usem-lab-en-splits \
    --split "$split" --out "$SCRATCH/lab/scores/$split.json"
done
just usem_embedded retrain-decide \
  --validation "$SCRATCH/lab/scores/validation.json" \
  --test "$SCRATCH/lab/scores/test.json" --out "$SCRATCH/lab/decision.json"
lab="$SCRATCH/lab"
cargo_host="$(cd ../esp-agent && just --evaluate host_cargo)"
git -C ../esp-agent switch --detach 8751e222e8eded566dcaddad3de1f202eeb8cd72
for shape in v4k-d128 v8k-d64 v4k-d64; do
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple -p esp-agent-pack -- \
    "$lab/$shape-f32" "$lab/$shape-f32/packed.bin")
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple -p esp-agent-pack -- \
    --encoding int8-row "$lab/$shape-f32" "$lab/$shape-int8-row/packed.bin")
done
just usem_embedded retrain-manifest --lab "$lab"
```

The sweep was run once. Retraining `v4k-d128` with `just usem_embedded train
--negatives triplet --lr 0.2 --epochs 3` from freshly widened rows gave a
`model.safetensors` that is byte for byte the one of the sweep
(SHA-256 `73758d71f0f76d36609160b76c505d0925f51b9279dde199ef4619b24f06a72c`),
so the teacher columns reproduced too. The board recipes and host fixture tests
are on the local branch `bench-117`. A session needs `source ~/export-esp.sh`.

## Results

### Start rows

Before training, on validation with INT8 per row. C3 makes 10 wrong actions, 19.12% routing and 62.95% Hit@3,
which equals the figures of #86.

| Start rows | Wrong actions | Routing |  Hit@3 | General Hit@3 | Shortfalls vs C3        |
| ---------- | ------------: | ------: | -----: | ------------: | ----------------------- |
| v4k-d128   |            21 |  21.61% | 62.95% |        46.70% | wrong_actions           |
| v8k-d64    |             8 |  18.74% | 62.23% |        53.85% | none                    |
| v4k-d64    |            33 |  18.93% | 57.55% |        43.41% | hit_at_3, wrong_actions |

### Recipe grid on validation

| Mode    | Rate | Epochs | 4k-d128 wrong | routing |  Hit@3 | 8k-d64 wrong | routing |  Hit@3 | 4k-d64 wrong | routing |  Hit@3 |
| ------- | ---: | -----: | ------------: | ------: | -----: | -----------: | ------: | -----: | -----------: | ------: | -----: |
| triplet | 0.05 |      1 |            20 |  21.22% | 62.59% |            7 |  18.16% | 61.87% |           33 |  18.74% | 57.55% |
| triplet | 0.05 |      3 |            20 |  20.46% | 62.23% |            7 |  18.16% | 62.23% |           34 |  18.55% | 56.47% |
| triplet |  0.2 |      1 |            19 |  19.31% | 62.23% |            6 |  17.97% | 61.87% |           31 |  18.16% | 56.83% |
| triplet |  0.2 |      3 |            19 |  17.21% | 66.19% |           11 |  17.97% | 63.31% |           22 |  16.25% | 61.87% |
| triplet |  1.0 |      1 |            19 |  16.25% | 66.91% |           32 |  16.44% | 63.67% |           21 |  13.58% | 60.07% |
| triplet |  1.0 |      3 |            71 |  17.78% | 64.03% |           97 |  21.80% | 58.63% |           70 |  17.02% | 58.63% |
| margin  | 0.05 |      1 |            22 |  21.61% | 62.23% |            6 |  18.36% | 61.51% |           32 |  18.93% | 57.19% |
| margin  | 0.05 |      3 |            20 |  20.27% | 62.59% |            6 |  17.97% | 62.23% |           34 |  18.55% | 56.83% |
| margin  |  0.2 |      1 |            22 |  20.65% | 62.59% |            9 |  18.93% | 61.51% |           38 |  19.31% | 56.47% |
| margin  |  0.2 |      3 |            20 |  17.97% | 66.19% |           13 |  17.97% | 64.75% |           26 |  17.02% | 61.87% |
| margin  |  1.0 |      1 |            24 |  17.78% | 66.19% |           40 |  17.02% | 61.87% |           12 |  16.44% | 59.71% |
| margin  |  1.0 |      3 |            58 |  21.99% | 58.27% |           66 |  25.05% | 58.63% |           50 |  21.61% | 53.96% |
| none    | 0.05 |      1 |            21 |  21.41% | 62.95% |            7 |  18.16% | 61.87% |           33 |  18.93% | 57.19% |
| none    | 0.05 |      3 |            20 |  20.84% | 62.59% |            6 |  18.16% | 62.23% |           34 |  18.36% | 56.12% |
| none    |  0.2 |      1 |            18 |  19.69% | 62.95% |            7 |  17.59% | 59.71% |           29 |  18.16% | 56.83% |
| none    |  0.2 |      3 |            15 |  16.63% | 67.27% |            9 |  17.78% | 63.67% |           24 |  16.63% | 61.15% |
| none    |  1.0 |      1 |             4 |  15.87% | 66.19% |            7 |  15.49% | 64.03% |           12 |  14.53% | 59.35% |
| none    |  1.0 |      3 |            18 |  17.40% | 59.71% |           16 |  20.27% | 57.55% |           15 |  16.44% | 55.76% |

The last six rows are the `none` reference runs, which could not be chosen. No selectable
recipe qualified: the best `v4k-d128` makes 19 wrong actions against 10 for C3.
The fallback rule chose **triplet, rate 0.2, 3 epochs**, written down at
2026-12-12T09:19:31+00:00 before test was scored. No run produced non-finite rows.

### Validation against C3

| Folder            | Routing | Wrong actions |  Hit@3 | General Hit@3 |          Routing Δ pts |            Hit@3 Δ pts | Shortfalls vs C3                |
| ----------------- | ------: | ------------: | -----: | ------------: | ---------------------: | ---------------------: | ------------------------------- |
| C3 (control)      |  19.12% |            10 | 62.95% |        58.24% |                        |                        |                                 |
| v4k-d128-f32      |  17.21% |            19 | 66.19% |        46.70% | -1.91 (-4.59 to +0.76) | +3.24 (-1.08 to +7.55) | routing_accuracy, wrong_actions |
| v4k-d128-int8-row |  17.21% |            19 | 66.19% |        46.70% | -1.91 (-4.59 to +0.76) | +3.24 (-1.08 to +7.55) | routing_accuracy, wrong_actions |
| v8k-d64-f32       |  18.16% |            12 | 63.31% |        52.20% | -0.96 (-2.87 to +0.96) | +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions |
| v8k-d64-int8-row  |  17.97% |            11 | 63.31% |        52.75% | -1.15 (-3.25 to +0.76) | +0.36 (-3.24 to +3.96) | routing_accuracy, wrong_actions |
| v4k-d64-f32       |  16.25% |            22 | 61.87% |        43.96% | -2.87 (-5.35 to -0.38) | -1.08 (-5.40 to +3.60) | routing_accuracy, wrong_actions |
| v4k-d64-int8-row  |  16.25% |            22 | 61.87% |        43.96% | -2.87 (-5.35 to -0.38) | -1.08 (-5.40 to +3.60) | routing_accuracy, wrong_actions |

The validation verdict is that `v4k-d128-int8-row` misses routing and wrong
actions, and does not clearly beat `v8k-d64-int8-row`: its Hit@3 is 2.88 points
higher and its routing is 0.76 points lower, both inside the "clearly beats"
band, but it makes 19 wrong actions against 11.

### Test against C3, scored once

| Folder            | Routing | Wrong actions |  Hit@3 | General Hit@3 |          Routing Δ pts |            Hit@3 Δ pts | Shortfalls vs C3                          |
| ----------------- | ------: | ------------: | -----: | ------------: | ---------------------: | ---------------------: | ----------------------------------------- |
| C3 (control)      |  19.86% |            10 | 65.61% |        61.70% |                        |                        |                                           |
| v4k-d128-f32      |  18.95% |            21 | 69.23% |        51.77% | -0.91 (-3.88 to +2.05) | +3.62 (+0.00 to +7.47) | wrong_actions                             |
| v4k-d128-int8-row |  18.95% |            21 | 69.23% |        51.77% | -0.91 (-3.88 to +2.05) | +3.62 (+0.00 to +7.47) | wrong_actions                             |
| v8k-d64-f32       |  17.35% |            11 | 64.25% |        48.94% | -2.51 (-4.79 to -0.23) | -1.36 (-4.07 to +1.36) | routing_accuracy, wrong_actions           |
| v8k-d64-int8-row  |  17.12% |            11 | 64.48% |        48.94% | -2.74 (-5.25 to -0.46) | -1.13 (-3.85 to +1.58) | routing_accuracy, wrong_actions           |
| v4k-d64-f32       |  16.21% |            19 | 61.54% |        48.94% | -3.65 (-6.16 to -1.37) | -4.07 (-7.47 to -0.68) | routing_accuracy, hit_at_3, wrong_actions |
| v4k-d64-int8-row  |  15.98% |            20 | 61.31% |        48.94% | -3.88 (-6.39 to -1.37) | -4.30 (-7.69 to -0.90) | routing_accuracy, hit_at_3, wrong_actions |

`v4k-d128-int8-row` against `v8k-d64` at the same encoding:

| Split      | Encoding |          Routing Δ pts |            Hit@3 Δ pts | Wrong actions (4k-d128 / 8k-d64) |
| ---------- | -------- | ---------------------: | ---------------------: | -------------------------------: |
| validation | f32      | -0.96 (-3.63 to +1.53) | +2.88 (-1.44 to +7.19) |                          19 / 12 |
| validation | int8-row | -0.76 (-3.25 to +1.72) | +2.88 (-1.44 to +7.19) |                          19 / 11 |
| test       | f32      | +1.60 (-1.14 to +4.34) | +4.98 (+1.36 to +8.60) |                          21 / 11 |
| test       | int8-row | +1.83 (-0.91 to +4.57) | +4.75 (+1.13 to +8.37) |                          21 / 11 |

INT8 per row against F32 of the same shape:

| Split      | Folder   | INT8 per row routing Δ vs F32 |         Hit@3 Δ vs F32 | Wrong actions F32 → INT8 |
| ---------- | -------- | ----------------------------: | ---------------------: | -----------------------: |
| validation | v4k-d128 |        +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |                  19 → 19 |
| validation | v8k-d64  |        -0.19 (-0.57 to +0.00) | +0.00 (+0.00 to +0.00) |                  12 → 11 |
| validation | v4k-d64  |        +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |                  22 → 22 |
| test       | v4k-d128 |        +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |                  21 → 21 |
| test       | v8k-d64  |        -0.23 (-0.68 to +0.00) | +0.23 (+0.00 to +0.68) |                  11 → 11 |
| test       | v4k-d64  |        -0.23 (-0.68 to +0.00) | -0.23 (-0.68 to +0.00) |                  19 → 20 |

### Subsets

Routing on unseen names and identifiers, Hit@3 on identifiers and on reserved
documents, with the number of cases in brackets. The subsets are small.

| Split      | Folder            | Unseen names routing | Identifiers routing | Identifiers Hit@3 | Reserved documents Hit@3 |
| ---------- | ----------------- | -------------------: | ------------------: | ----------------: | -----------------------: |
| validation | C3                |                  n/a |           50.0% (4) |        100.0% (3) |                      n/a |
| validation | v4k-d128-int8-row |                  n/a |           75.0% (4) |        100.0% (3) |                      n/a |
| validation | v8k-d64-int8-row  |                  n/a |           50.0% (4) |        100.0% (3) |                      n/a |
| validation | v4k-d64-int8-row  |                  n/a |           50.0% (4) |        100.0% (3) |                      n/a |
| test       | C3                |           4.7% (150) |           4.7% (43) |        100.0% (3) |               71.0% (93) |
| test       | v4k-d128-int8-row |           6.0% (150) |           4.7% (43) |        100.0% (3) |               72.0% (93) |
| test       | v8k-d64-int8-row  |           4.7% (150) |           2.3% (43) |        100.0% (3) |               66.7% (93) |
| test       | v4k-d64-int8-row  |           2.7% (150) |           2.3% (43) |        100.0% (3) |               66.7% (93) |

### Copied rows (#86), for comparison

| Split      | Folder (copied rows, #86) | Routing | Wrong actions |  Hit@3 | Shortfalls vs C3                          |
| ---------- | ------------------------- | ------: | ------------: | -----: | ----------------------------------------- |
| validation | v4k-int8-row              |  18.93% |            33 | 57.55% | hit_at_3, wrong_actions                   |
| validation | v8k-int8-row              |  18.74% |             8 | 62.23% | none                                      |
| test       | v4k-int8-row              |  18.04% |            23 | 57.69% | routing_accuracy, hit_at_3, wrong_actions |
| test       | v8k-int8-row              |  19.63% |            11 | 63.35% | wrong_actions                             |

### Bytes

| Folder            | Header | Vocabulary | Padding | Scales |     Table | Total bytes |
| ----------------- | -----: | ---------: | ------: | -----: | --------: | ----------: |
| v4k-d128-f32      |     64 |     59,755 |       1 |      0 | 2,048,000 |   2,107,820 |
| v4k-d128-int8-row |     64 |     59,755 |       1 | 16,000 |   512,000 |     587,820 |
| v4k-d64-f32       |     64 |     59,755 |       1 |      0 | 1,024,000 |   1,083,820 |
| v4k-d64-int8-row  |     64 |     59,755 |       1 | 16,000 |   256,000 |     331,820 |
| v8k-d64-f32       |     64 |    122,179 |       1 |      0 | 2,048,000 |   2,170,244 |
| v8k-d64-int8-row  |     64 |    122,179 |       1 | 32,000 |   512,000 |     666,244 |

Each INT8 image equals the expected total: 587,820, 666,244 and 331,820 bytes.
`retrain-manifest` passed: every image decodes to the scored rows.

### Board

| Run                       | Firmware bytes | Peak heap | Stack used | Cold search µs | Warm search µs | Cold turn µs | Warm turn µs | Warmed search allocs | Search passed | Turn passed | Limits                                             |
| ------------------------- | -------------: | --------: | ---------: | -------------: | -------------: | -----------: | -----------: | -------------------: | ------------: | ----------: | -------------------------------------------------- |
| 1. usem-d64-f32           |      4,563,200 |     4,000 |      4,176 |          1,274 |            580 |        2,006 |        2,967 |                    0 |      11 of 12 |    12 of 12 | met                                                |
| 2. usem-d64-int8-row      |      1,610,656 |     4,000 |      4,176 |          1,058 |            516 |        1,996 |        3,043 |                    0 |      11 of 12 |    12 of 12 | met                                                |
| 3. usem-v8k-int8-row      |        889,120 |     4,000 |      4,144 |          1,003 |            512 |        2,004 |        2,940 |                    0 |      10 of 12 |    12 of 12 | met                                                |
| 4. usem-v4k-d128-int8-row |        823,392 |     6,608 |      4,144 |          1,205 |            807 |        2,001 |        3,321 |                    0 |      11 of 12 |    12 of 12 | missed peak_heap_le_f32+1024, warm_search_le_1.25x |
| 5. usem-v8k-d64-int8-row  |        889,120 |     4,000 |      4,144 |          1,006 |            513 |        2,008 |        2,957 |                    0 |      10 of 12 |    12 of 12 | met                                                |
| 6. usem-v4k-d64-int8-row  |        561,248 |     4,000 |      4,144 |            953 |            536 |        2,022 |        2,972 |                    0 |      10 of 12 |    12 of 12 | met                                                |
| 7. usem-d64-f32           |      4,563,200 |     4,000 |      4,176 |          1,274 |            580 |        2,005 |        2,967 |                    0 |      11 of 12 |    12 of 12 | met                                                |

The host fixtures matched every token id and kept the vector difference below
1.2e-7 for all six folders, at widths 64 and 128. On the board
`usem-v4k-d128-int8-row` misses two limits: peak heap is 6,608 bytes against a
limit of 5,024, and warm search is 807 µs against a limit of 725. Its warm turn
(3,321 µs against 3,708) is inside the limit. `usem-v8k-d64-int8-row` and
`usem-v4k-d64-int8-row` meet every limit. The closing `usem-d64-f32` run
repeats the first, so the session did not drift.

### Missing measurements

- One seed, one start for width 128, one board and one run per build.
- F32 builds did not run on the board, and energy is unmeasured.
- The `none` runs were not eligible, so a `none` recipe was not evaluated on
  test.
- General English is reported and gates nothing.

## Discussion

**Verdict.** The 4,000 entry vocabulary is dropped. The first rule of the stop
rule that failed is the validation limits (routing and wrong actions): trained
4,000 × 128 makes 19 wrong actions on validation against 10 for C3, and its
routing is 17.21% against a floor of 18.16% (0.95 × C3). It also fails rule 2
because of wrong actions (19 against 11 for `v8k-d64`). Rule 3 would have failed
too: 21 wrong actions on test against 10. The packed size of
`v4k-d128-int8-row` is 587,820 bytes, 78,424 bytes under `v8k-d64-int8-row`
(666,244).

**What retraining did.** At width 64, training cut the wrong actions of 4,000
entries from 33 to 22 on validation (23 to 19–20 on test), but routing fell and
the limits were still missed. Width 128 with teacher columns did most of the
rest: the untrained start rows already make 21 wrong actions, and training moved
them to 19. Width therefore helps Hit@3 more than it helps wrong actions: on test,
`v4k-d128` reaches 69.23% against 61.31% for `v4k-d64` (66.19% against 61.87% on
validation), while wrong actions change little (21 against 20 on test, 19
against 22 on validation). Training did not help the copied
8,000 × 64 rows: wrong actions rose from 8 to 11 on validation and routing fell
from 18.74% to 17.97%, so the trained control now misses the routing limit that
the copied rows met.

**Did the negatives control wrong actions?** Not in this study. At rate 0.2 and
3 epochs the C3 recipe (`none`) made 15 and 9 wrong actions on `v4k-d128` and
`v8k-d64`, against 19 and 11 for `triplet` and 20 and 13 for `margin`. The
`none` runs at rate 1.0 for one epoch made 4 and 7 wrong actions, but the
routing of 4,000 × 128 fell to 15.87%, which is a loss of 3.3 points. Those runs
were never eligible, and choosing one now would be choosing on the grid after
the fact. They say that wrong actions and routing trade against each other at
this size more than the loss design matters.

**What the diagnostic says.** Trained `v4k-d64` is worse than trained
`v4k-d128` on every validation figure that matters here (22 against 19 wrong
actions, 16.25% against 17.21% routing, 61.87% against 66.19% Hit@3). That
supports width, not training, as the main lever, and it does not rescue the
shape: `v4k-d64` is 331,820 bytes and fails the 5 point limits of the 250K shape on both
splits.

**Board.** Width 128 raises the peak heap by 2,608 bytes and the warm search
latency by 39% over the first run (807 against 580 µs). Both are one run each,
and we did not investigate why. 4,000 × 128 has a cost on the board that
4,000 × 64 does not, on top of the quality result.

**Maintainer decision (2026-12-12).** The 4,000 entry vocabulary is dropped, and
so is the 250K member of the family. The second is a scope decision: the
evidence here covers 4,000 × 64 only, which fails the limits on both splits.
16,000 × 16 and 8,000 × 32 were not trained in this study. The family keeps 500K
and 1M.

**What #87 can reuse.** The `v8k-d64-*` folders at `713eb55` are the trained
8,000 × 64 with this recipe. They are not better than the copied `v8k-int8-row`
rows of #86, which met every validation limit, so #87 should start the 8,000 × 64
shape from the #86 rows and judge any training against them. The `v4k-d128-*`
and `v4k-d64-*` folders are reusable only as negative evidence: the measured
blocker is above. The recipe, the grid and the choice rule are in the Lab model
for training 16,000 × 32.

**Limits of the evidence.** One seed, one start for width 128, and small splits:
the paired intervals above are wide, and a difference of one case is not
evidence. The recipe grid has one batch size and no weighting of the negative
loss.

## References

- [veeso/esp-agent#117][i117]: this study.
- [veeso/esp-agent#86][i86] and its [report][r86]: the vocabulary sizes.
- [veeso/esp-agent#87][i87]: the 500K model.
- [veeso/esp-agent#88][i88] and its [report][r88]: the reference model.
- [veeso/esp-agent#111][i111]: the umbrella issue.

[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i111]: https://github.com/veeso/esp-agent/issues/111
[i117]: https://github.com/veeso/esp-agent/issues/117
[lab]: https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/tree/713eb55dc673f71886d91442bda8835435b45608
[lab86]: https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/tree/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967
[ref]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
[teacher]: https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
[r86]: 2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md
[r88]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
