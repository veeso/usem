<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Shrink the embedded vocabulary without losing token-to-row alignment

## Abstract

We asked how far the vocabulary of the embedded reference model can shrink
before it loses embedded commands and manual answers. From the 16,000 × 64
reference ("C3") we built vocabularies of 4,000, 8,000 and 16,000 entries at
width 64, with no retraining. Every token takes its row by token string, and
each folder is packed as INT8 with one scale per row (F32 only for comparison).
On validation, 16,000 and 8,000 entries stay within every limit and 4,000
entries do not, so 8,000 was selected. On the test split, scored once, 16,000
entries again stay within every limit. 8,000 entries make one more wrong action
than C3 (11 against 10) and lose 2.3 points of manual Hit@3. 4,000 entries fail
routing, Hit@3 and wrong actions. The INT8 images pack into 331,820, 666,244 and
1,336,616 bytes, against 1,332,152 for C3 at the same precision. On one ESP32-S3
every candidate meets the board limits, and the packed size changes the
firmware image and does not raise the latency, the heap or the stack. Quality figures and
byte counts are host results. The board figures are one run per build.

## Introduction

[veeso/esp-agent#86][i86] asks how many vocabulary entries an embedded static
model needs. The table holds vocabulary × width values, so the vocabulary is
the other axis of the shrink that [veeso/esp-agent#84][i84] studied for width
and precision. A smaller vocabulary frees flash, but it splits words into more
pieces and may lose names and identifiers that the training text never showed.

The maintainer set the scope on 2026-12-11:

- The sizes are 4,000, 8,000 and 16,000 entries, all at width 64. These are the
  family sizes that are not larger than Potion 2M (29,528 entries). 10,000 is
  not built, and 32,000 is dropped.
- Rows are copied from C3. There is no retraining. Retraining is for
  [veeso/esp-agent#87][i87].
- F32 is a host comparison only. Only INT8 with one scale per row goes on the
  board, the winner of the #84 study.
- No esp-agent change is pushed. The board work lives on a local branch.
- The 32,000 × 16 and 32,000 × 32 shapes are removed from the family and from
  the [specification][spec]. The description of [veeso/esp-agent#111][i111]
  records every change that touches one of its children.

## Methods

### Pinned inputs

| Input                    | Revision                                                                                                                                                                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reference model          | folder `c3-embedded-adapted` of [`veeso/usem-lab-potion-2m-embedded-en`][ref] at `24153ed1a280396342271b3163d1174b1764e4cb`                                                                                                      |
| INT8 control             | folder `d64-int8-row` of [`veeso/usem-lab-embedded-en-precision-width`][lab84] at `5fc34580094be7c7b2da6e43f489a884649d4e46`, packed SHA-256 `2ab62278384390c94d5c8a9ecd7e5bf48ba48e9e5ce49de20d492ad59457f5aa`, 1,332,152 bytes |
| Tokens and fallback rows | [`minishlab/potion-base-2M`][potion] at `389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da`                                                                                                                                               |
| Split                    | [`veeso/usem-lab-en-splits`][split] at `fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`, salt `usem-0.8-en-v1`                                                                                                                         |
| Packer                   | `esp-agent-pack` of esp-agent `main` at `8751e222e8eded566dcaddad3de1f202eeb8cd72`                                                                                                                                               |
| Output                   | [`veeso/usem-lab-embedded-en-vocab-size`][lab] at `b9d9351b6186e4a582987ccdb2e5b6f9d83c2967`; `manifest.json` lists the SHA-256 of every file of the six folders                                                                 |

The tool refuses a reference folder whose checksums differ from the pins.

### Vocabulary selection

The method is the settled one of the [#88 report][r88] (`build_vocab`). It
reads the train split only. It keeps the special tokens and the mandatory
characters with their `##` forms. It adds up to 1,000 whole words that the
train text has at least 20 times and that Potion splits in two or more pieces
(517 qualify). It fills the remaining slots with the Potion pieces that the
train text uses most, and then with unused pieces ranked by closeness of
meaning to the used ones.

This study changes one thing: the **English filler rule**. A slot that no train
text uses is a candidate only when every character of the piece, after a
leading `##`, is in the kept alphabet. The alphabet is ASCII 33 to 126 and
every other character that the train text has at least five times (119 in
all). Without the rule, the unused slots keep what C3 holds there: 1,564 entries
that contain a non-ASCII character, 1,546 of them single characters. The rule changes nothing at 4,000 and
8,000 entries: building them with and without it gives the same tokens (0 and 3 slots are filler). At 16,000
entries it replaces 1,564 entries.

### Rows and alignment

A token takes its row **by token string, never by id**, because ids shift when
the vocabulary shrinks:

1. the C3 row, if C3 has the token;
2. else the Potion row, if Potion has it;
3. else the mean of the Potion rows of the token's pieces.

Rule 3 was never needed. Each folder is `v<size>-<encoding>`. The `-f32` folder
holds the rows as float32. The `-int8-row` folder holds the same rows with one
symmetric INT8 scale per row, `scale = max(abs(x)) / 127`, and its
`model.safetensors` holds the decoded F32 table, which scores as the stored
bytes do.

The build checks these before it writes a folder, and the manifest step checks
the last one again on the packed images:

- Tokenizer ids are exactly 0 to n−1, and the id of `plan.tokens[i]` is i.
- `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]` and `[MASK]` keep ids 0 to 4, in the
  vocabulary, in `added_tokens` and in the post processor.
- The table has n rows and is the array that was written. The rule above is
  applied by `aligned_rows`, and a unit test pins it with vocabularies whose
  ids differ. `unused_rows_changed`, the count of reference rows of tokens that
  training never saw and that differ from Potion's, is recorded and is 0 in
  every `recipe.json`.
- `reference.json` holds the token ids and the vector of every fixture text:
  the special tokens, `##ing`, `overheating`, `°C and µs`, an identifier text,
  and the first 20 words that the size splits and C3 does not (validation words
  only). The Rust host tests of esp-agent check the packed image against it.
- `esp-agent-pack` wrote each `packed.bin`, and decoding it gives exactly the
  rows of `model.safetensors`. The INT8 images are packed from the F32 folder.

### Held-out subsets

Besides the full splits, three subsets of the cases are scored. They are small
and are reported only.

- **Identifiers.** Words with a digit and a letter (such as `gpio12`) that occur
  in validation or test and never in train: 295 words. A case is in the subset
  when it holds one.
- **Unseen names.** Commands that contain a value of a `reserved` slot of the
  authored families (robot and device names). Only test commands contain them.
- **Reserved documents.** Manual questions whose passages all come from the
  documents that only the test split holds.

Coverage is measured on the commands, passages and queries of each split, on
the SQuAD questions and paragraphs, and on the 295 identifiers and the 28
reserved names (73 words, 57 distinct) as words.

### Scores and limits

The scores and the paired bootstrap are those of the [#84 report][r84]: command
routing under esp-agent's default match policy (similarity 0.20, margin 0.15,
known-token ratio 0.5, 8 training examples per intent), wrong actions (negative
commands accepted), manual Hit@3, and SQuAD Hit@3 for general English, which is
reported only.

A size passes when routing and Hit@3 both exceed 0.95 times C3 and lose at most
**5 points at 4,000 entries, 3 at 8,000 and 2 at 16,000**, with no more wrong
actions than C3. The limits were fixed before scoring. The selection takes the
smallest size whose INT8 per row variant misses no limit on validation. It was
written down at 19:49, before the test split was scored once for every
variant. Sizes gate nothing.

### Board

One ESP32-S3 (rev. v0.2, 240 MHz, no PSRAM) ran the `baseline` firmware with
each model in the release profile, in one session and in this order:
`usem-d64-f32`, `usem-d64-int8-row`, the three candidates, and `usem-d64-f32`
again to see drift. The limits were fixed before the session. In the same
session as `usem-d64-f32`, mean warm search and mean warm turn at most 1.25
times its value, peak heap and stack at most its value plus 1,024 bytes, and
zero allocations on a warmed search.

### Reproduction

```sh
just fetch_model experiments/usem-lab-potion-2m-embedded-en
just fetch_model experiments/usem-lab-en-splits
git -C experiments/usem-lab-potion-2m-embedded-en lfs pull
git -C experiments/usem-lab-en-splits lfs pull
just usem_embedded vocab-sizes \
  --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted \
  --dataset experiments/usem-lab-en-splits --out lab
lab="$PWD/lab"
cargo_host="$(cd ../esp-agent && just --evaluate host_cargo)"
for size in 4k 8k 16k; do
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple -p esp-agent-pack -- \
    "$lab/v$size-f32" "$lab/v$size-f32/packed.bin")
  (cd ../esp-agent && $cargo_host run --locked --release --target host-tuple -p esp-agent-pack -- \
    --encoding int8-row "$lab/v$size-f32" "$lab/v$size-int8-row/packed.bin")
done
just usem_embedded vocab-manifest --lab lab
for split in validation test; do
  just usem_embedded score-vocab-sizes \
    --reference experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted \
    --lab lab --dataset experiments/usem-lab-en-splits \
    --split "$split" --out "lab/scores/$split.json"
done
```

Packing runs in esp-agent at `8751e22`. A second build into another directory
gave a `manifest.json` and files identical to the first. The board recipes
(`usem-v4k-int8-row`, `usem-v8k-int8-row` and `usem-v16k-int8-row` features of
the `baseline` example, `download_usem_vocab`, and the host fixture tests of
`esp-agent-bench`) are commit `4288bbf` of the local esp-agent branch
`bench-86`. That branch is not pushed. The session needs
`source ~/export-esp.sh` for the Xtensa toolchain.

## Results

### Vocabularies

| Size | Entries | Mandatory | New words | Used in train | English filler | Rows from C3 | Rows from Potion | Rows from pieces |
| ---- | ------: | --------: | --------: | ------------: | -------------: | -----------: | ---------------: | ---------------: |
| v4k  |   4,000 |       185 |       517 |         3,951 |              0 |        3,971 |               29 |                0 |
| v8k  |   8,000 |       185 |       517 |         7,948 |              3 |        7,968 |               32 |                0 |
| v16k |  16,000 |       185 |       517 |         9,827 |          6,124 |       14,436 |            1,564 |                0 |

At 4,000 entries the 185 mandatory entries and the 517 new words come first,
which leaves 3,298 slots for Potion pieces. The "Rows from Potion" column counts
tokens that C3 does not have. At 16,000 entries these are the 1,564
entries of C3 with a non-ASCII character (1,546 of them single characters) that
the English filler rule replaced with ASCII pieces such as `##33` and `##6th`.

### Coverage

Unknown piece rate (%):

| Vocabulary      |  train | validation |   test |  SQuAD | identifiers |  names |
| --------------- | -----: | ---------: | -----: | -----: | ----------: | -----: |
| C3 (16,000)     | 0.0060 |     0.0000 | 0.0017 | 0.0280 |      0.1096 | 0.0000 |
| Potion (29,528) | 0.0056 |     0.0000 | 0.0016 | 0.0202 |      0.1075 | 0.0000 |
| v4k             | 0.0083 |     0.0048 | 0.0106 | 0.0611 |      0.6440 | 0.0000 |
| v8k             | 0.0069 |     0.0052 | 0.0088 | 0.0704 |      0.7535 | 0.0000 |
| v16k            | 0.0060 |     0.0047 | 0.0090 | 0.0757 |      0.7795 | 0.0000 |

Pieces per word:

| Vocabulary      | train | validation |  test | SQuAD | identifiers | names |
| --------------- | ----: | ---------: | ----: | ----: | ----------: | ----: |
| C3 (16,000)     | 1.048 |      1.065 | 1.072 | 1.280 |       3.091 | 1.397 |
| Potion (29,528) | 1.123 |      1.112 | 1.122 | 1.090 |       3.152 | 1.178 |
| v4k             | 1.142 |      1.179 | 1.198 | 1.778 |       3.685 | 1.959 |
| v8k             | 1.058 |      1.080 | 1.091 | 1.455 |       3.149 | 1.657 |
| v16k            | 1.047 |      1.063 | 1.071 | 1.252 |       3.044 | 1.397 |

Pieces per text, mean:

| Vocabulary      | train | validation | test | SQuAD | identifiers | names |
| --------------- | ----: | ---------: | ---: | ----: | ----------: | ----: |
| C3 (16,000)     |  41.7 |       47.1 | 51.0 | 101.9 |         3.1 |   3.6 |
| Potion (29,528) |  44.7 |       49.2 | 53.4 |  86.8 |         3.2 |   3.1 |
| v4k             |  45.5 |       52.2 | 57.0 | 141.5 |         3.7 |   5.1 |
| v8k             |  42.1 |       47.8 | 51.9 | 115.8 |         3.1 |   4.3 |
| v16k            |  41.7 |       47.0 | 50.9 |  99.7 |         3.0 |   3.6 |

Pieces per text, 95th percentile (before the 512 piece cut):

| Vocabulary      | train | validation | test | SQuAD | identifiers | names |
| --------------- | ----: | ---------: | ---: | ----: | ----------: | ----: |
| C3 (16,000)     |   117 |        120 |  121 |   287 |           5 |     6 |
| Potion (29,528) |   124 |        125 |  124 |   244 |           5 |     5 |
| v4k             |   127 |        135 |  139 |   406 |           6 |     8 |
| v8k             |   117 |        122 |  123 |   328 |           5 |     7 |
| v16k            |   117 |        120 |  121 |   284 |           5 |     6 |

The sets hold 696,224 (train),
141,070 (validation),
165,806 (test) and
159,229 (SQuAD) words, plus the 295
identifiers and the 73 name words. The 16,000 entry vocabulary has the pieces per word of
C3, or fewer, on every set. The 8,000 entry vocabulary needs 1.7% more pieces per test
text than C3 and the 4,000 entry vocabulary 11.7% more. The 4,000 entry
vocabulary needs 39% more pieces on SQuAD.

The 16,000 entry vocabulary has a higher unknown rate on identifiers (0.78%)
than C3 (0.11%). The cause is one character: 6 of the 295 identifiers contain
`π` (`2πf`, `4π10`). C3 held `##π` as filler, the English rule drops it, and
those words become `[UNK]`.

Words that C3 holds whole and the size splits:

| Vocabulary | Distinct words split in validation | Distinct words split in test | Split names (of 57 distinct) | Split identifiers (of 295) |
| ---------- | ---------------------------------: | ---------------------------: | ---------------------------: | -------------------------: |
| potion     |                                353 |                          376 |                            2 |                          0 |
| v4k        |                              2,080 |                        2,283 |                           11 |                          0 |
| v8k        |                                547 |                          603 |                            8 |                          0 |
| v16k       |                                  0 |                            0 |                            0 |                          0 |

The 4,000 entry vocabulary splits everyday words of the test split: `stem` (131, `st+##em`), `seat` (78, `se+##at`), `meeting` (75, `meet+##ing`), `ball` (65, `ba+##l+##l`), `news` (64, `new+##s`), `duty` (55, `dut+##y`), `globe` (53, `g+##lo+##b+##e`), `weather` (51, `we+##at+##he+##r`). The 8,000 entry vocabulary splits
fewer: `globe` (53, `g+##lo+##be`), `orion` (37, `or+##ion`), `ups` (31, `up+##s`), `song` (24, `son+##g`), `qualifiers` (23, `qu+##ali+##fi+##ers`), `songs` (18, `son+##gs`), `reply` (17, `rep+##ly`), `resonance` (17, `res+##ona+##nce`). The 16,000 entry vocabulary splits none. Each entry gives the word, its count and its
pieces. `coverage.json` lists the 50 most frequent split words of each set.

### Bytes

| Folder                 | Header and padding | Vocabulary | Scales |     Table | Packed total | Saved vs control |
| ---------------------- | -----------------: | ---------: | -----: | --------: | -----------: | ---------------: |
| v4k-f32                |                 65 |     59,755 |      0 | 1,024,000 |    1,083,820 |                  |
| v4k-int8-row           |                 65 |     59,755 | 16,000 |   256,000 |      331,820 |        1,000,332 |
| v8k-f32                |                 65 |    122,179 |      0 | 2,048,000 |    2,170,244 |                  |
| v8k-int8-row           |                 65 |    122,179 | 32,000 |   512,000 |      666,244 |          665,908 |
| v16k-f32               |                 67 |    248,549 |      0 | 4,096,000 |    4,344,616 |                  |
| v16k-int8-row          |                 67 |    248,549 | 64,000 | 1,024,000 |    1,336,616 |           -4,464 |
| d64-int8-row (control) |                 64 |    244,088 | 64,000 | 1,024,000 |    1,332,152 |                0 |

The control is `d64-int8-row` of the #84 study. The 16,000 entry INT8 image is
4,464 bytes larger than the control, because its vocabulary string is longer
(248,549 against 244,088 bytes). The saving of the 4,000 entry INT8 image is
1,000,332 bytes (75%), and that of the 8,000 entry image is 665,908 bytes (50%).

### Validation

| Folder        | Routing % | Wrong actions | Hit@3 % | SQuAD Hit@3 % |     Δ routing (points) |       Δ Hit@3 (points) | Misses                  |
| ------------- | --------: | ------------: | ------: | ------------: | ---------------------: | ---------------------: | ----------------------- |
| reference     |     19.12 |            10 |   62.95 |         58.24 |                        |                        |                         |
| v16k-f32      |     18.93 |            10 |   62.59 |         53.85 | -0.19 (-0.57 to +0.00) | -0.36 (-1.08 to +0.00) | none                    |
| v16k-int8-row |     18.93 |            10 |   62.59 |         53.85 | -0.19 (-0.57 to +0.00) | -0.36 (-1.08 to +0.00) | none                    |
| v4k-f32       |     18.93 |            31 |   57.55 |         42.86 | -0.19 (-2.49 to +2.10) | -5.40 (-9.71 to -1.08) | hit_at_3, wrong_actions |
| v4k-int8-row  |     18.93 |            33 |   57.55 |         43.41 | -0.19 (-2.49 to +2.10) | -5.40 (-9.71 to -1.08) | hit_at_3, wrong_actions |
| v8k-f32       |     18.74 |             8 |   62.23 |         53.30 | -0.38 (-1.34 to +0.57) | -0.72 (-3.24 to +1.80) | none                    |
| v8k-int8-row  |     18.74 |             8 |   62.23 |         53.85 | -0.38 (-1.34 to +0.57) | -0.72 (-2.88 to +1.44) | none                    |

Δ columns are paired bootstrap differences against C3 with the 95% interval.
Routing is 19.12% for C3, so it differs from the sizes only by a few cases and
carries little weight in the comparison. The 4,000 entry vocabulary makes 31
(F32) and 33 (INT8 per row) wrong actions against 10, and loses 5.4 points of
Hit@3, which exceeds the 5 point limit, and its wrong actions rise. 8,000 and
16,000 entries miss no limit. On SQuAD (reported only), 16,000 entries are 4.4
points under C3 (interval −8.2 to −0.6).
**The selection is 8,000 entries.**

### Test

| Folder        | Routing % | Wrong actions | Hit@3 % | SQuAD Hit@3 % |     Δ routing (points) |        Δ Hit@3 (points) | Misses                                    |
| ------------- | --------: | ------------: | ------: | ------------: | ---------------------: | ----------------------: | ----------------------------------------- |
| reference     |     19.86 |            10 |   65.61 |         61.70 |                        |                         |                                           |
| v16k-f32      |     19.86 |            10 |   65.61 |         60.99 | +0.00 (+0.00 to +0.00) |  +0.00 (-0.90 to +0.90) | none                                      |
| v16k-int8-row |     19.86 |            10 |   65.84 |         59.57 | +0.00 (+0.00 to +0.00) |  +0.23 (-0.68 to +1.36) | none                                      |
| v4k-f32       |     18.04 |            23 |   57.92 |         45.39 | -1.83 (-3.65 to +0.00) | -7.69 (-11.31 to -4.30) | routing_accuracy, hit_at_3, wrong_actions |
| v4k-int8-row  |     18.04 |            23 |   57.69 |         45.39 | -1.83 (-3.65 to +0.00) | -7.92 (-11.31 to -4.52) | routing_accuracy, hit_at_3, wrong_actions |
| v8k-f32       |     19.63 |            11 |   63.57 |         50.35 | -0.23 (-1.37 to +0.91) |  -2.04 (-3.62 to -0.45) | wrong_actions                             |
| v8k-int8-row  |     19.63 |            11 |   63.35 |         50.35 | -0.23 (-1.37 to +0.91) |  -2.26 (-4.07 to -0.68) | wrong_actions                             |

The 16,000 entry vocabulary matches C3 within noise (Hit@3 +0.23 points for
INT8, 95% interval −0.68 to +1.36). The 8,000 entry vocabulary makes 11 wrong
actions against 10, which is one case over the limit, and loses 2.26 points of
Hit@3 (interval −4.07 to −0.68), inside the 3 point limit. The 4,000 entry
vocabulary loses 7.9 points of Hit@3 and 1.8 points of routing and makes 23
wrong actions. INT8 per row and F32 differ by at most 0.23 points of Hit@3 at
every size. On SQuAD, reported only, the 16,000 entry vocabulary loses 2.1
points, the 8,000 entry vocabulary 11.4 points and the 4,000 entry vocabulary
16.3 points.

### Subsets

Validation, INT8 per row. Its identifier cases are 4 commands and 3 queries and
carry no evidence:

| Folder        | Subset             | Routing cases / correct | Hit@3 cases / hit |
| ------------- | ------------------ | ----------------------: | ----------------: |
| reference     | identifiers        |               4 / 50.0% |        3 / 100.0% |
| reference     | reserved documents |                       0 |                 0 |
| reference     | unseen names       |                       0 |                 0 |
| v16k-int8-row | identifiers        |               4 / 50.0% |        3 / 100.0% |
| v16k-int8-row | reserved documents |                       0 |                 0 |
| v16k-int8-row | unseen names       |                       0 |                 0 |
| v4k-int8-row  | identifiers        |                4 / 0.0% |        3 / 100.0% |
| v4k-int8-row  | reserved documents |                       0 |                 0 |
| v4k-int8-row  | unseen names       |                       0 |                 0 |
| v8k-int8-row  | identifiers        |                4 / 0.0% |        3 / 100.0% |
| v8k-int8-row  | reserved documents |                       0 |                 0 |
| v8k-int8-row  | unseen names       |                       0 |                 0 |

Test, INT8 per row:

| Folder        | Subset             | Routing cases / correct | Hit@3 cases / hit |
| ------------- | ------------------ | ----------------------: | ----------------: |
| reference     | identifiers        |               43 / 4.7% |        3 / 100.0% |
| reference     | reserved documents |                       0 |        93 / 71.0% |
| reference     | unseen names       |              150 / 4.7% |                 0 |
| v16k-int8-row | identifiers        |               43 / 4.7% |        3 / 100.0% |
| v16k-int8-row | reserved documents |                       0 |        93 / 72.0% |
| v16k-int8-row | unseen names       |              150 / 4.7% |                 0 |
| v4k-int8-row  | identifiers        |               43 / 2.3% |        3 / 100.0% |
| v4k-int8-row  | reserved documents |                       0 |        93 / 65.6% |
| v4k-int8-row  | unseen names       |              150 / 2.7% |                 0 |
| v8k-int8-row  | identifiers        |               43 / 4.7% |        3 / 100.0% |
| v8k-int8-row  | reserved documents |                       0 |        93 / 69.9% |
| v8k-int8-row  | unseen names       |              150 / 6.0% |                 0 |

On reserved documents, Hit@3 is 71.0% for C3, 72.0% at 16,000, 69.9% at 8,000
and 65.6% at 4,000 entries. On unseen names, routing is right in 4 to 9 of 150
cases at every size (4.7% for C3, 4.7% at 16,000, 6.0% at 8,000 and 2.7% at
4,000 entries), so these counts show no separation from C3.
Identifiers hold 3 manual questions and 43 commands, and the differences are
one case.

### Board

| Folder                | Firmware bytes | Peak heap | Stack used | Cold search µs | Warm search µs | Cold turn µs | Warm turn µs | Warmed search allocs | Search passed | Turn passed | Limits |
| --------------------- | -------------: | --------: | ---------: | -------------: | -------------: | -----------: | -----------: | -------------------: | ------------: | ----------: | ------ |
| 1. usem-d64-f32       |      4,563,200 |     4,000 |      4,176 |          1,274 |            580 |        2,006 |        2,967 |                    0 |      11 of 12 |    12 of 12 | met    |
| 2. usem-d64-int8-row  |      1,610,656 |     4,000 |      4,176 |          1,059 |            516 |        1,995 |        3,043 |                    0 |      11 of 12 |    12 of 12 | met    |
| 3. usem-v4k-int8-row  |        561,248 |     4,000 |      4,144 |            970 |            538 |        2,017 |        2,969 |                    0 |      10 of 12 |    12 of 12 | met    |
| 4. usem-v8k-int8-row  |        889,120 |     4,000 |      4,144 |          1,003 |            512 |        2,003 |        2,940 |                    0 |      10 of 12 |    12 of 12 | met    |
| 5. usem-v16k-int8-row |      1,609,824 |     4,000 |      4,144 |          1,112 |            517 |        2,015 |        2,971 |                    0 |      11 of 12 |    12 of 12 | met    |
| 6. usem-d64-f32       |      4,563,200 |     4,000 |      4,176 |          1,274 |            580 |        2,006 |        2,967 |                    0 |      11 of 12 |    12 of 12 | met    |

Each limit is judged against the first `usem-d64-f32` run. The closing
`usem-d64-f32` run repeats it exactly in every column, so the session did not
drift. Failing search cases:

- `usem-d64-f32` (run 1): motor-overheat (ranking)
- `usem-d64-int8-row` (run 2): motor-overheat (ranking)
- `usem-v4k-int8-row` (run 3): motor-overheat (ranking), off-topic (unsupported)
- `usem-v8k-int8-row` (run 4): motor-overheat (ranking), off-topic (unsupported)
- `usem-v16k-int8-row` (run 5): motor-overheat (ranking)
- `usem-d64-f32` (run 6): motor-overheat (ranking)

The turn cases pass in all builds. Flash image sizes of the firmware (the
`baseline` example with the model embedded):

| Firmware build     | Flash image bytes | Against `usem-d64-int8-row` |
| ------------------ | ----------------: | --------------------------: |
| usem-d64-int8-row  |         1,610,656 |                           0 |
| usem-v4k-int8-row  |           561,248 |                   1,049,408 |
| usem-v8k-int8-row  |           889,120 |                     721,536 |
| usem-v16k-int8-row |         1,609,824 |                         832 |

### Missing measurements

- F32 vocabulary variants did not run on the board (out of scope).
- Potion 2M was not scored again. Its figures are those of the #88 report.
- 10,000, 12,000 and 32,000 entry vocabularies were not built.
- The board figures are one run per build on one board.

## Discussion

**How far the vocabulary can shrink.** At width 64 with no retraining, 16,000
entries keep every gated embedded metric, and the packed size is that of C3 at
the same precision. 8,000 entries halve the packed image (666,244 bytes) and
cut the firmware image by 45% (889,120 against 1,610,656 bytes). They are inside every limit
on validation and miss exactly one on test: one more wrong action. 4,000 entries
save three quarters of the image and fail on both splits.

**The selection and the negative result.** The selection was made on
validation, as planned, and was not changed after the test split. On test the
8,000 entry vocabulary is one case over the wrong action limit. Its Hit@3 loss
is inside the 3 point limit, but the 95% interval of the loss excludes zero. We
read this as "8,000 entries are at the edge of what copied rows can do", not as
a pass. The board agrees in kind: the 4,000 and 8,000 entry builds fail the
`off-topic (unsupported)` search case, which F32 and the 16,000 entry build
pass. On test the host points the same way (11 wrong actions against 10); on
validation 8,000 entries make fewer (8 against 10).

**Reading the coverage losses.** The pieces per word are the clearest signal.
The 16,000 entry vocabulary splits no word that C3 holds whole, but it does
change the tokenization of held-out text: pieces of dropped characters become
`[UNK]` (0.0090% on test against 0.0017%) and some ASCII pieces differ. On
validation its SQuAD Hit@3 is 4.4 points under C3, which is reported only. The 8,000 entry vocabulary splits words such as `song`
and `reply`, and the 4,000 entry vocabulary splits `news`, `weather` and
`meeting`. A split word is not an unknown word, so the loss shows in Hit@3 and not in the
unknown rate. Unknown rates stay below 0.011% on the three splits for every
size. At 16,000 entries the unknown rate on identifiers is dominated by `π`,
which is a choice of the English rule. At 4,000 and 8,000 entries `##π` is
absent with or without the rule.

**Precision.** INT8 per row adds at most 0.23 points of Hit@3 at any size, as in
the #84 study. On validation at 4,000 entries it makes 33 wrong actions against
31 for F32, which the score file flags as a precision shortfall. F32 stays a comparison and has no board runs here.

**Board.** The packed size does not raise latency, heap or stack at this scale:
warm turn is 2,940 to 2,971 µs against 2,967 µs for F32, and the INT8 builds
search 7% to 12% faster when warm (512 to 538 µs, and 516 µs for
`usem-d64-int8-row`, against 580 µs). We did not investigate that difference.
The saving shows in the flash image.

**Limits.** Rows are copied from C3, so a smaller vocabulary may do better
after training at its own shape. Routing accuracy is about 20% even for C3 under
the default policy, so wrong actions and Hit@3 carry the comparison. The
identifier and name subsets hold a few dozen cases, and a difference of one
case is not evidence. The English filler rule was designed on the train split,
and its effect on `π` was found afterwards on the held-out identifiers. We did
not tune it.

**What can proceed for #87.** The folders `v16k-*` and `v8k-*` at the pinned
revision give the tokenizers and the width 64 rows to start from, with the
coverage losses above. The specification starts the 500K study with
16,000 × 32 and 8,000 × 64 and then tests 4,000 × 128. The 8,000 entry result
means that training at 8,000 × 64 should be judged against C3, not against the
copied rows, and a pass there will show what retraining adds. The 4,000 entry
tokenizer breaks everyday words, so 4,000 × 128 depends on retraining
recovering that. It is the riskiest shape of the three. The 32,000 entry shapes
are not needed: no vocabulary larger than Potion's was tested, and the 16,000
entry vocabulary already finds more manual answers than Potion's.

## References

- [veeso/esp-agent#86][i86]: this study.
- [veeso/esp-agent#84][i84] and its [report][r84]: precision and width.
- [veeso/esp-agent#85][i85]: board cost of the encodings.
- [veeso/esp-agent#87][i87]: the 500K model.
- [veeso/esp-agent#88][i88] and its [report][r88]: the reference model.
- [veeso/esp-agent#111][i111]: the umbrella issue.
- The [specification][spec].

[i84]: https://github.com/veeso/esp-agent/issues/84
[i85]: https://github.com/veeso/esp-agent/issues/85
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i111]: https://github.com/veeso/esp-agent/issues/111
[lab]: https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/tree/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967
[lab84]: https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/tree/5fc34580094be7c7b2da6e43f489a884649d4e46
[potion]: https://huggingface.co/minishlab/potion-base-2M/tree/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da
[r84]: 2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md
[r88]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
[ref]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[spec]: ../specification.md
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
