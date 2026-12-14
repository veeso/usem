<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Build one multilingual ESP embedding model for six languages

## Abstract

A firmware that serves several languages, or that finds a manual passage written
in another language, needs one model for all of them. We combined the
vocabularies, rows and training text of the six dedicated µSEM editions
(English, Italian, French, German, Simplified Chinese and Spanish) into one
model per size. The vocabulary is the union of the six edition vocabularies,
each row starts as the mean of the edition rows weighted by how often each
language's training text uses the token, and the rows are then aligned on the
text of all six languages together against the vectors of µSEM-1M-en. We froze
the scoring rule before training, chose a run per size on validation, and scored
test once. µSEM-500K-multilingual holds 26,714 entries and 1,709,696 weights in
a 2,225,776 byte image. µSEM-1M-multilingual holds 43,456 entries and 2,781,184
weights in a 3,627,004 byte image. On test, the 500K misses two limits of the
frozen rule (Italian routing against Potion, and Chinese wrong actions against
Potion). The 1M misses those two and the English Hit@3 against the dedicated
English edition. Mean Hit@3 across the 30 language directions is 48.71% for the
500K and 43.65% for the 1M, against 24.06% for Potion multilingual cut to 64
values and 40.76% at its full 256 values. On the ESP32-S3, both sizes meet every
board limit in every language except one: the Italian 1M warm search takes 773
µs against a limit of 761 µs. The 1M does not beat the 500K across languages, so
it does not earn its extra 1.4 MB. The maintainer chose to publish both sizes.
The two models suit single-board computers better than microcontrollers.

## Introduction

[veeso/usem#18][i18] (formerly [veeso/esp-agent#109][i109]) originally asked
for one shared six-language model for firmware that searches across languages.
The twelve dedicated editions
([veeso/esp-agent#110][i110]) are each tuned to one language, and they share the
vector space of µSEM-1M-en, because each was aligned with its vectors. That
makes their rows comparable, and it suggests a direct construction: take the
union of their vocabularies and average the rows of a token across languages.

The research questions are:

- Can one table serve all six languages with a loss in command routing and
  manual retrieval that the maintainer accepts?
- How well does it find a passage written in another language, in each of the 30
  ordered pairs of languages?
- What does it cost on the ESP32-S3, and is the 1M worth more than the 500K?

The maintainer set these rules on 2026-12-13. Build two sizes, although the
issue asks for 1M only. Do not drop a size automatically, and let the maintainer
decide per size after reading the evidence. Keep the names
`µSEM-500K-multilingual` and `µSEM-1M-multilingual`, although the tables hold
more than 512,000 and 1,024,000 weights, because here the size names the
editions that were combined. Judge size by measurement, because the 1 MB and 1.5
MB ceilings do not apply.

## Methods

### Pinned inputs

| Use                     | Repository                                                           | Revision                                                                                                         |
| ----------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Dedicated 500K editions | [veeso/usem-500k-en, -it, -fr, -de, -zh, -es][models]                | en `340146fd9be3`, it `8fb69bf6f021`, fr `e4a18e61a3e5`, de `1f8289da733d`, zh `40ed24816527`, es `ecb8d50cd07c` |
| Dedicated 1M editions   | [veeso/usem-1m-en, -it, -fr, -de, -zh, -es][models]                  | en `4f355e3469b5`, it `af6688ede9de`, fr `16704389c92b`, de `5394b6d933e8`, zh `7a2e2a6b22eb`, es `9196153e4654` |
| Alignment target        | [veeso/usem-1m-en][en1m]                                             | `4f355e3469b5578a8e7e2cb7b33680bce4a512c5`                                                                       |
| Data                    | [veeso/usem-corpus-multilingual][corpus]                             | `3408a47b61c6184392eaae164b669b0ff69fe08f` (data commit `43e249183a19`, card fixed after)                        |
| Reference (MIT)         | [minishlab/potion-multilingual-128M][potion]                         | `73908c3438cf03b6a01bcb9611d62b23d0726f08`                                                                       |
| Pieces (Apache-2.0)     | [google-bert/bert-base-multilingual-uncased][bert]                   | `7cbf9a625e29989f6b9c6c2fa68234c304f7e38f`                                                                       |
| Packer and firmware     | [veeso/esp-agent][agent]                                             | `577171a57bcde60c40228ac17c1ec14d73007c4b`                                                                       |
| Lab                     | [veeso/usem-lab-multilingual][lab]                                   | `a61fbe02dd1d051f69e1a56f12faa5b6aa2d38cf`                                                                       |
| Releases                | [veeso/usem-500k-multilingual][m5], [veeso/usem-1m-multilingual][m1] | `c1398d9656747249856ba2fbd6d32a58770d3d14`, `5457ac96982a92460a3e425b4f89162059a7c454`                           |

The six language datasets are the registered revisions in the
[registry](../index.md): English `443c3f8499c4`, Italian `27899ca861e6`, French
`ce6e2644aa83`, German `6c186d49536b`, Simplified Chinese `84c2799c43e5` and
Spanish `e7daa785c14f`.

### Dataset

`multilingual-data` joins the six datasets into µSEM-Corpus-multilingual, one
folder per language with 151,853 records. It refuses to build when:

- an id that is shared by several languages sits in different splits, because the translation of
  a held-out command or passage would then be in training;
- a training passage or query matches normalized text in the same table in
  another language's held-out split.

It drops a training command that equals a held-out command of another language.
Three commands were dropped, the English, German and Spanish copies of
`massive:5328` (`rock`), because Italian holds the same text out as
`massive:3352` in validation. The dedicated German and Spanish editions already
used `rock` in alignment, and rows for its tokens from those editions still
contribute to the shared initialization. The checks work within each table.
The Italian test command `massive:14707` (`azioni`) also appears as a heading
in openHAB and ROS 2 training passages, and alignment uses those headings.
These cases measure performance on held-out records whose text was seen in
another context. The build and its checks are in
`tools/usem_embedded/multilingual_data.py`.

### Combination and alignment

For each size, the vocabulary is the union of the six edition vocabularies:
26,714 entries at 500K and 43,456 at 1M. At 500K, 19,192 entries belong to one
edition and 2,214 to all six. At 1M, 24,913 belong to one and 3,717 to all six.
Each row starts as the mean of the edition rows, weighted by how often each
language's training text uses the token, and as a plain mean when no language
uses it. A token that only one language uses therefore takes the row of that
edition, and the untrained filler rows of the others do not dilute it. The
dedicated tokenizers matched 25,126 distinct entries at 500K and 29,488 at 1M
when counting training text for these initialization weights.

The rows are then aligned with Adam on an embedding bag over the training text
of all six languages together. Each text aims at the vector that µSEM-1M-en
gives its English original, as the editions did. An optional contrastive step
follows. Each size runs a grid of 12 runs: 20, 30, 45 and 60 alignment epochs,
each with no contrastive step, one epoch (`c1`) or three epochs (`c3`) of
`MultipleNegativesRankingLoss`. One seed (42) is used.

### Frozen rule

The local development commit `69527db` recorded `shared_misses` and
`choose_run` before training. The branch squash incorporated that commit.
The [public Lab freeze][lab-freeze] contains the selected artifacts and
validation scores and precedes the addition of test scores. A candidate
misses `<language>:reference:<metric>` when, on the same cases and against
Potion multilingual cut to 64 values:

- routing accuracy or Hit@3 is at most 0.95 times the reference, or more than
  3 points (500K) or 2 points (1M) below it;
- it makes more wrong actions than the reference.

It misses `<language>:dedicated:<metric>` when routing accuracy or Hit@3 is more
than 5 points below the dedicated edition of that language and size. It misses
`<query>><passage>:reference:hit_at_3` when the Hit@3 of a direction is more
than the same loss limit below Potion at 64 values. A tolerance of 1e-9 applies.
`choose_run` picks the run with the fewest misses on validation, then the best
mean of routing accuracy, Hit@3 and cross-language Hit@3, then the first in grid
order. Within-language and cross-language manual retrieval use the same pool
of 3,481 passages per language for both query splits, with 1,621 validation
passages and 1,860 test passages. Validation embeds test passages as
distractors before model selection. Test queries are scored once, after the
choice is committed. Queries whose passages are absent from the other
language are skipped, because the datasets dropped different duplicates.

### Board

The board is an ESP32-S3-WROOM-1-N16R8 (revision v0.2, 16 MB flash) at 240 MHz
with PSRAM disabled, in one session on one board. The order is Potion 2M, then
each size in each of the six languages, plain and with `usem-fixture`, then
Potion 2M again. Each language ran with its own corpus and queries, with the
text block of `reference.json` that starts at 33 times the index of the
language. The limits are those of [releasing](../releasing.md): warm search and
turn at most 1.25 times Potion, no allocation on a warmed search, peak heap at
most 90% and stack at most 75% of what is available, cold latency at most 500
ms, a firmware image smaller than Potion's, and the fixture within 1e-5. The two
Potion runs differ by 0.00%. The benchmark harness was the local esp-agent
`bench-18` overlay at `369822a07858d8f3bdb13d7a39bcb082bc29cb7e`, based on
the public firmware revision listed above. The published records are the
[500K board results][board5] and [1M board results][board1].

### Reproduction

Run from the µSEM checkout with the six source dataset and twelve dedicated
model submodules initialized at their registered revisions. The pinned
packer build uses the host Rust 1.100 toolchain.

```sh
work=$(mktemp -d)
corpus="$work/usem-corpus-multilingual"
lab="$work/lab"
potion="$work/potion"
hf download minishlab/potion-multilingual-128M model.safetensors tokenizer.json \
  --revision 73908c3438cf03b6a01bcb9611d62b23d0726f08 --local-dir "$potion"
cargo +1.100 install --git https://github.com/veeso/esp-agent \
  --rev 577171a57bcde60c40228ac17c1ec14d73007c4b --root "$work/packer" esp-agent-pack

just usem_embedded multilingual-data --sources datasets --out "$corpus"
just usem_embedded multilingual-train --dataset "$corpus" \
  --releases models --reference "$potion" --out "$lab" \
  --dataset-revision 43e249183a194abc2f352d3907a00151f5410ee6
for folder in "$lab"/multilingual-*-int8-row; do
  "$work/packer/bin/esp-agent-pack" --encoding int8-row "$folder" "$folder/packed.bin"
done
for split in validation test; do
  just usem_embedded multilingual-score --dataset "$corpus" \
    --releases models --reference "$potion" --lab "$lab" --split "$split" \
    --out "$lab/scores/multilingual-$split.json"
done
```

A new training run can differ from the pinned Lab. The release builder
requires exact checksums, so build from the published Lab revision.

```sh
release_work=$(mktemp -d)
pinned_lab="$release_work/lab"
lab_revision=a61fbe02dd1d051f69e1a56f12faa5b6aa2d38cf
hf download veeso/usem-lab-multilingual --revision "$lab_revision" --local-dir "$pinned_lab"
for size in 500k 1m; do
  release="$release_work/usem-$size-multilingual"
  just usem_embedded release-build --repository "usem-$size-multilingual" \
    --lab "$pinned_lab" --out "$release"
  just usem_embedded release-check --folder "$release"
done
```

Run the board session in the local esp-agent checkout at the `bench-18` overlay
with the ESP toolchain loaded and the board connected. Close each serial monitor
after it prints the full report. The public firmware revision lacks the local
recipes. The published board results above record the session for readers with
access to the public revision only.

```sh
just download_usem_multilingual "$pinned_lab" "$lab_revision"
just baseline_s3 potion-base-2M
for size in 500k 1m; do
  for language in en it fr de zh es; do
    just use_usem_multilingual "$language" "$size"
    just baseline_s3 usem-edition
    just baseline_s3 usem-edition "--features usem-fixture"
  done
done
just baseline_s3 potion-base-2M
```

## Results

### Choice on validation

The vocabulary and rows of both sizes were built once. The chosen run is
`align30-c1` for the 500K and `align45-c3` for the 1M. Validation scores equal
the dedicated scores of the 2026-12-13 report on the same cases (for example
17.94%, 9 wrong actions and 58.27% for µSEM-1M-it).

#### µSEM-500K-multilingual grid

| Run            | Misses | Routing accuracy | Hit@3 on manuals | Cross-language Hit@3 |
| -------------- | -----: | ---------------: | ---------------: | -------------------: |
| `align20-none` |      6 |           18.64% |           51.32% |               41.61% |
| `align20-c1`   |      6 |           18.35% |           51.86% |               42.40% |
| `align20-c3`   |      4 |           17.29% |           52.64% |               38.63% |
| `align30-none` |      5 |           18.65% |           51.56% |               41.51% |
| `align30-c1`   |      4 |           17.99% |           53.12% |               42.61% |
| `align30-c3`   |      5 |           16.73% |           53.18% |               39.26% |
| `align45-none` |      7 |           18.40% |           51.44% |               41.58% |
| `align45-c1`   |      5 |           17.93% |           52.76% |               42.59% |
| `align45-c3`   |      7 |           17.03% |           52.64% |               39.83% |
| `align60-none` |      7 |           18.39% |           51.50% |               41.25% |
| `align60-c1`   |      4 |           17.97% |           52.22% |               42.11% |
| `align60-c3`   |      4 |           17.24% |           52.88% |               39.75% |

#### µSEM-1M-multilingual grid

| Run            | Misses | Routing accuracy | Hit@3 on manuals | Cross-language Hit@3 |
| -------------- | -----: | ---------------: | ---------------: | -------------------: |
| `align20-none` |      7 |           18.19% |           51.14% |               42.03% |
| `align20-c1`   |      7 |           17.64% |           52.22% |               42.84% |
| `align20-c3`   |      5 |           16.34% |           52.76% |               38.84% |
| `align30-none` |      5 |           18.49% |           51.92% |               42.03% |
| `align30-c1`   |      6 |           17.70% |           53.30% |               43.11% |
| `align30-c3`   |      5 |           16.24% |           54.14% |               39.60% |
| `align45-none` |      4 |           18.36% |           52.46% |               42.25% |
| `align45-c1`   |      5 |           17.67% |           53.66% |               42.88% |
| `align45-c3`   |      3 |           16.45% |           53.60% |               40.16% |
| `align60-none` |      6 |           18.01% |           52.58% |               41.74% |
| `align60-c1`   |      6 |           17.42% |           54.20% |               42.49% |
| `align60-c3`   |      4 |           16.46% |           53.90% |               40.04% |

The best run still misses 4 limits at 500K and 3 at 1M on validation, and no run
misses none. The grid was not extended after that.

### Per language

Each table compares the model with the dedicated edition of the same language
and size name, and with Potion multilingual at 64 values, on the same cases.
The shared 500K uses 3.34–3.42 times the packed bytes of a single dedicated
500K. The shared 1M uses 2.71–2.75 times the packed bytes of a single dedicated
1M. A quality comparison at comparable packed flash budgets remains
unmeasured. Changes are in points, with 95% paired intervals in brackets.
The dedicated English edition is the English release.

#### µSEM-500K-multilingual, test

| Language | Measure          | Multilingual | Dedicated |  Change from dedicated | Potion, 64 values |      Change from Potion |
| -------- | ---------------- | -----------: | --------: | ---------------------: | ----------------: | ----------------------: |
| it       | Routing accuracy |       18.78% |    18.78% |   +0.00 [-2.58, +2.58] |            20.89% |    -2.11 [-5.87, +1.64] |
| it       | Hit@3 on manuals |       60.86% |    61.54% |   -0.68 [-4.75, +3.39] |            45.25% | +15.61 [+10.18, +21.04] |
| it       | General Hit@3    |       34.75% |    39.01% |  -4.26 [-12.77, +4.96] |            44.68% |   -9.93 [-19.86, +0.00] |
| it       | Wrong actions    |     8 of 741 |        14 |                    n/a |                27 |                     n/a |
| en       | Routing accuracy |       21.00% |    19.63% |   +1.37 [-1.14, +3.88] |            15.75% |    +5.25 [+1.83, +8.68] |
| en       | Hit@3 on manuals |       61.09% |    63.35% |   -2.26 [-6.33, +1.81] |            50.68% |  +10.41 [+5.20, +15.84] |
| en       | General Hit@3    |       43.26% |    50.35% |  -7.09 [-16.31, +2.13] |            50.35% |   -7.09 [-16.31, +1.42] |
| en       | Wrong actions    |    13 of 745 |        11 |                    n/a |                16 |                     n/a |
| fr       | Routing accuracy |       18.89% |    18.89% |   +0.00 [-1.84, +1.84] |            15.67% |    +3.23 [-0.46, +6.68] |
| fr       | Hit@3 on manuals |       59.95% |    61.31% |   -1.36 [-4.98, +2.26] |            46.15% |  +13.80 [+8.37, +19.46] |
| fr       | General Hit@3    |       39.72% |    48.94% |  -9.22 [-17.02, -1.42] |            43.97% |   -4.26 [-14.18, +6.38] |
| fr       | Wrong actions    |    16 of 741 |        14 |                    n/a |                29 |                     n/a |
| de       | Routing accuracy |       17.20% |    16.74% |   +0.46 [-2.06, +2.98] |            12.61% |    +4.59 [+0.92, +8.26] |
| de       | Hit@3 on manuals |       57.92% |    54.75% |   +3.17 [-0.90, +7.01] |            42.76% |  +15.16 [+9.73, +20.81] |
| de       | General Hit@3    |       31.21% |    42.55% | -11.35 [-19.86, -3.55] |            53.19% | -21.99 [-31.21, -12.77] |
| de       | Wrong actions    |    11 of 741 |        12 |                    n/a |                28 |                     n/a |
| zh       | Routing accuracy |       19.26% |    19.72% |   -0.46 [-2.78, +1.86] |            14.15% |    +5.10 [+1.62, +8.82] |
| zh       | Hit@3 on manuals |       59.95% |    61.76% |   -1.81 [-5.20, +1.58] |            46.83% |  +13.12 [+7.92, +18.55] |
| zh       | General Hit@3    |       39.01% |    42.55% |   -3.55 [-9.22, +1.42] |            46.10% |   -7.09 [-16.31, +2.13] |
| zh       | Wrong actions    |    20 of 742 |        26 |                    n/a |                10 |                     n/a |
| es       | Routing accuracy |       19.72% |    19.03% |   +0.70 [-2.09, +3.48] |            16.24% |    +3.48 [-0.46, +7.42] |
| es       | Hit@3 on manuals |       59.05% |    60.86% |   -1.81 [-6.11, +2.26] |            44.12% |  +14.93 [+9.73, +20.14] |
| es       | General Hit@3    |       44.68% |    45.39% |   -0.71 [-9.93, +8.51] |            46.10% |   -1.42 [-10.64, +7.09] |
| es       | Wrong actions    |    18 of 740 |        20 |                    n/a |                32 |                     n/a |

#### µSEM-500K-multilingual, validation

| Language | Routing accuracy | Wrong actions | Hit@3 on manuals | General Hit@3 | Dedicated routing | Dedicated Hit@3 |
| -------- | ---------------: | ------------: | ---------------: | ------------: | ----------------: | --------------: |
| it       |           16.94% |     11 of 754 |           55.40% |        29.12% |            18.75% |          57.55% |
| en       |           21.03% |     23 of 767 |           55.04% |        39.56% |            18.74% |          62.23% |
| fr       |           17.36% |     18 of 744 |           54.68% |        32.42% |            18.15% |          55.40% |
| de       |           17.53% |      7 of 752 |           48.20% |        30.22% |            17.15% |          50.36% |
| zh       |           19.28% |     10 of 753 |           50.72% |        28.02% |            20.88% |          52.52% |
| es       |           15.78% |      9 of 758 |           54.68% |        32.97% |            17.95% |          59.35% |

#### µSEM-1M-multilingual, test

| Language | Measure          | Multilingual | Dedicated |  Change from dedicated | Potion, 64 values |      Change from Potion |
| -------- | ---------------- | -----------: | --------: | ---------------------: | ----------------: | ----------------------: |
| it       | Routing accuracy |       16.90% |    17.37% |   -0.47 [-2.82, +1.88] |            20.89% |    -3.99 [-7.98, -0.23] |
| it       | Hit@3 on manuals |       62.44% |    59.73% |   +2.71 [-1.36, +6.79] |            45.25% | +17.19 [+11.76, +22.63] |
| it       | General Hit@3    |       34.75% |    39.01% |  -4.26 [-13.48, +4.96] |            44.68% |   -9.93 [-19.86, +0.00] |
| it       | Wrong actions    |     7 of 741 |        13 |                    n/a |                27 |                     n/a |
| en       | Routing accuracy |       18.95% |    19.86% |   -0.91 [-3.20, +1.14] |            15.75% |    +3.20 [-0.46, +6.85] |
| en       | Hit@3 on manuals |       60.63% |    65.84% |   -5.20 [-9.28, -1.13] |            50.68% |   +9.95 [+4.75, +15.38] |
| en       | General Hit@3    |       48.23% |    59.57% | -11.35 [-19.15, -3.55] |            50.35% |   -2.13 [-10.64, +6.38] |
| en       | Wrong actions    |    13 of 745 |        10 |                    n/a |                16 |                     n/a |
| fr       | Routing accuracy |       17.28% |    18.89% |   -1.61 [-3.92, +0.69] |            15.67% |    +1.61 [-1.84, +5.07] |
| fr       | Hit@3 on manuals |       59.95% |    58.14% |   +1.81 [-1.81, +5.43] |            46.15% |  +13.80 [+8.37, +19.00] |
| fr       | General Hit@3    |       42.55% |    40.43% |   +2.13 [-5.67, +9.93] |            43.97% |   -1.42 [-11.35, +8.51] |
| fr       | Wrong actions    |    12 of 741 |        16 |                    n/a |                29 |                     n/a |
| de       | Routing accuracy |       15.60% |    16.06% |   -0.46 [-3.21, +2.29] |            12.61% |    +2.98 [-0.46, +6.65] |
| de       | Hit@3 on manuals |       57.47% |    57.69% |   -0.23 [-4.30, +3.85] |            42.76% |  +14.71 [+9.28, +20.36] |
| de       | General Hit@3    |       39.01% |    32.62% |  +6.38 [-2.84, +15.60] |            53.19% |  -14.18 [-24.11, -4.26] |
| de       | Wrong actions    |    16 of 741 |        14 |                    n/a |                28 |                     n/a |
| zh       | Routing accuracy |       17.63% |    19.49% |   -1.86 [-4.18, +0.46] |            14.15% |    +3.48 [-0.23, +7.19] |
| zh       | Hit@3 on manuals |       60.63% |    62.67% |   -2.04 [-5.66, +1.58] |            46.83% |  +13.80 [+8.59, +19.23] |
| zh       | General Hit@3    |       38.30% |    41.13% |   -2.84 [-9.22, +3.55] |            46.10% |   -7.80 [-17.02, +1.42] |
| zh       | Wrong actions    |    20 of 742 |        26 |                    n/a |                10 |                     n/a |
| es       | Routing accuracy |       16.71% |    19.72% |   -3.02 [-6.03, -0.23] |            16.24% |    +0.46 [-3.48, +4.41] |
| es       | Hit@3 on manuals |       61.76% |    61.09% |   +0.68 [-3.39, +4.75] |            44.12% | +17.65 [+12.22, +22.85] |
| es       | General Hit@3    |       36.88% |    43.26% |  -6.38 [-15.60, +2.84] |            46.10% |   -9.22 [-19.15, +0.71] |
| es       | Wrong actions    |    18 of 740 |        17 |                    n/a |                32 |                     n/a |

#### µSEM-1M-multilingual, validation

| Language | Routing accuracy | Wrong actions | Hit@3 on manuals | General Hit@3 | Dedicated routing | Dedicated Hit@3 |
| -------- | ---------------: | ------------: | ---------------: | ------------: | ----------------: | --------------: |
| it       |           15.93% |      8 of 754 |           55.40% |        35.16% |            17.94% |          58.27% |
| en       |           18.74% |     14 of 767 |           57.91% |        43.41% |            18.93% |          62.59% |
| fr       |           15.98% |      9 of 744 |           53.96% |        36.26% |            19.33% |          54.32% |
| de       |           15.80% |      9 of 752 |           49.64% |        35.16% |            16.57% |          52.88% |
| zh       |           18.27% |     11 of 753 |           49.64% |        26.92% |            20.68% |          52.52% |
| es       |           14.00% |     10 of 758 |           55.04% |        38.46% |            18.15% |          57.91% |

### Across languages

#### µSEM-500K-multilingual across languages

Test, Hit@3 over 442 questions in each direction. The row is the language of the
question and the column is the language of the passages. The mean of the 30
directions is 48.71%, against 24.06% for Potion multilingual at 64 values and
40.76% at its full 256 values.

| Query \ passage |     en |     it |     fr |     de |     zh |     es |   Mean |
| --------------- | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| en              |      - | 52.49% | 52.49% | 50.45% | 44.80% | 52.49% | 50.54% |
| it              | 49.32% |      - | 52.71% | 50.68% | 45.70% | 52.26% | 50.14% |
| fr              | 50.90% | 50.00% |      - | 49.77% | 45.02% | 51.81% | 49.50% |
| de              | 47.29% | 50.23% | 48.64% |      - | 45.93% | 48.42% | 48.10% |
| zh              | 43.44% | 43.21% | 44.80% | 41.86% |      - | 42.53% | 43.17% |
| es              | 51.36% | 51.81% | 53.62% | 50.45% | 46.83% |      - | 50.81% |
| Mean            | 48.46% | 49.55% | 50.45% | 48.64% | 45.66% | 49.50% | 48.71% |

The smallest gain over Potion at 64 values in any direction is 14.93 points, and
the lowest bound of its 95% interval over all 30 directions is +9.50 points. The
model is below Potion at 256 values in 5 directions: `es>en`, `es>it`, `fr>en`,
`fr>it`, `it>en`.

Validation, Hit@3 over 278 questions in each direction. The mean is 42.61%,
against 18.62% and 36.38% for Potion at 64 and 256 values.

| Query \ passage |     en |     it |     fr |     de |     zh |     es |   Mean |
| --------------- | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| en              |      - | 47.84% | 50.00% | 41.73% | 41.73% | 49.28% | 46.12% |
| it              | 44.24% |      - | 44.96% | 42.09% | 39.57% | 44.96% | 43.17% |
| fr              | 46.76% | 48.56% |      - | 44.24% | 34.89% | 48.56% | 44.60% |
| de              | 41.37% | 42.81% | 43.17% |      - | 36.69% | 40.65% | 40.94% |
| zh              | 37.05% | 35.97% | 38.85% | 33.09% |      - | 34.89% | 35.97% |
| es              | 46.40% | 49.64% | 48.20% | 43.17% | 37.05% |      - | 44.89% |
| Mean            | 43.17% | 44.96% | 45.04% | 40.86% | 37.99% | 43.67% | 42.61% |

#### µSEM-1M-multilingual across languages

Test, Hit@3 over 442 questions in each direction. The row is the language of the
question and the column is the language of the passages. The mean of the 30
directions is 43.65%, against 24.06% for Potion multilingual at 64 values and
40.76% at its full 256 values.

| Query \ passage |     en |     it |     fr |     de |     zh |     es |   Mean |
| --------------- | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| en              |      - | 53.17% | 51.58% | 50.68% | 34.62% | 48.87% | 47.78% |
| it              | 50.45% |      - | 49.10% | 49.10% | 29.86% | 51.81% | 46.06% |
| fr              | 47.06% | 49.55% |      - | 47.06% | 28.28% | 48.64% | 44.12% |
| de              | 47.29% | 46.61% | 45.70% |      - | 32.81% | 44.80% | 43.44% |
| zh              | 36.65% | 35.07% | 33.48% | 36.43% |      - | 33.26% | 34.98% |
| es              | 48.42% | 52.04% | 53.85% | 45.48% | 27.83% |      - | 45.52% |
| Mean            | 45.97% | 47.29% | 46.74% | 45.75% | 30.68% | 45.48% | 43.65% |

The smallest gain over Potion at 64 values in any direction is 9.50 points, and
the lowest bound of its 95% interval over all 30 directions is +4.75 points. The
model is below Potion at 256 values in 9 directions: `es>en`, `es>zh`, `fr>en`,
`fr>es`, `fr>it`, `fr>zh`, `it>en`, `it>zh`, `zh>en`.

Validation, Hit@3 over 278 questions in each direction. The mean is 40.16%,
against 18.62% and 36.38% for Potion at 64 and 256 values.

| Query \ passage |     en |     it |     fr |     de |     zh |     es |   Mean |
| --------------- | -----: | -----: | -----: | -----: | -----: | -----: | -----: |
| en              |      - | 48.20% | 49.64% | 47.48% | 34.17% | 50.36% | 45.97% |
| it              | 48.20% |      - | 44.96% | 44.60% | 26.62% | 46.04% | 42.09% |
| fr              | 47.12% | 45.32% |      - | 42.09% | 28.06% | 48.56% | 42.23% |
| de              | 41.37% | 38.85% | 43.17% |      - | 27.70% | 40.65% | 38.35% |
| zh              | 33.81% | 29.14% | 32.01% | 32.01% |      - | 29.50% | 31.29% |
| es              | 47.12% | 46.40% | 47.12% | 40.65% | 23.74% |      - | 41.01% |
| Mean            | 43.53% | 41.58% | 43.38% | 41.37% | 28.06% | 43.02% | 40.16% |

### Misses of the frozen rule

- µSEM-500K-multilingual, validation: `en:reference:wrong_actions`, `en:dedicated:hit_at_3`, `it:reference:routing_accuracy`, `zh:reference:wrong_actions`.
- µSEM-1M-multilingual, validation: `it:reference:routing_accuracy`, `zh:reference:wrong_actions`, `es:reference:routing_accuracy`.
- µSEM-500K-multilingual, test: `it:reference:routing_accuracy`, `zh:reference:wrong_actions`.
- µSEM-1M-multilingual, test: `en:dedicated:hit_at_3`, `it:reference:routing_accuracy`, `zh:reference:wrong_actions`.

On test, `it:reference:routing_accuracy` is 18.78% (500K) and 16.90% (1M)
against 20.89% for Potion at 64 values, both at or below 0.95 times the
reference. `zh:reference:wrong_actions` is 20 for both sizes against 10.
`en:dedicated:hit_at_3` for the 1M is 5.20 points below µSEM-1M-en. No
cross-language direction misses its limit.

### Board

#### µSEM-500K-multilingual

| Run       | Search warm (µs) | Turn warm (µs) | Search cold (µs) | Turn cold (µs) | Peak heap (bytes) | Stack used (bytes) | Firmware image (bytes) | Fixture difference | Failing cases                                                                    |
| --------- | ---------------: | -------------: | ---------------: | -------------: | ----------------: | -----------------: | ---------------------: | -----------------: | -------------------------------------------------------------------------------- |
| Potion 2M |              609 |          3,003 |            1,527 |          1,995 |             4,000 |              4,176 |              8,238,400 |                  - | motor-overheat (ranking), wire-display (ranking)                                 |
| en        |              530 |          2,970 |            1,170 |          2,022 |             4,000 |              4,176 |              2,462,752 |              6e-08 | motor-overheat (ranking), crash-diagnosis (ambiguous)                            |
| it        |              720 |          2,969 |            1,648 |          2,014 |             4,088 |              4,176 |              2,462,752 |              3e-08 | none                                                                             |
| fr        |              641 |          2,969 |            1,230 |          2,009 |             4,120 |              4,176 |              2,462,752 |            8.9e-08 | crash-diagnosis (ambiguous)                                                      |
| de        |              704 |          2,969 |            1,500 |          2,011 |             4,056 |              4,176 |              2,462,752 |              6e-08 | motor-overheat (ranking), bearing-replace (ranking), crash-diagnosis (ambiguous) |
| zh        |              498 |          2,968 |              957 |          2,015 |             3,932 |              4,176 |              2,462,752 |              3e-08 | motor-overheat (ranking), off-topic (unsupported)                                |
| es        |              649 |          2,970 |            1,272 |          2,011 |             4,108 |              4,176 |              2,462,752 |              6e-08 | crash-diagnosis (ambiguous)                                                      |

#### µSEM-1M-multilingual

| Run       | Search warm (µs) | Turn warm (µs) | Search cold (µs) | Turn cold (µs) | Peak heap (bytes) | Stack used (bytes) | Firmware image (bytes) | Fixture difference | Failing cases                                                                    |
| --------- | ---------------: | -------------: | ---------------: | -------------: | ----------------: | -----------------: | ---------------------: | -----------------: | -------------------------------------------------------------------------------- |
| Potion 2M |              609 |          3,003 |            1,527 |          1,995 |             4,000 |              4,176 |              8,238,400 |                  - | motor-overheat (ranking), wire-display (ranking)                                 |
| en        |              552 |          2,976 |            1,217 |          2,021 |             4,000 |              4,176 |              3,904,544 |              6e-08 | motor-overheat (ranking), crash-diagnosis (ambiguous)                            |
| it        |              773 |          2,977 |            1,736 |          2,020 |             4,088 |              4,176 |              3,904,544 |              6e-08 | bearing-replace (ranking)                                                        |
| fr        |              686 |          2,977 |            1,295 |          2,018 |             4,120 |              4,176 |              3,904,544 |              6e-08 | crash-diagnosis (ambiguous)                                                      |
| de        |              757 |          2,976 |            1,608 |          2,020 |             4,056 |              4,176 |              3,904,544 |            8.9e-08 | motor-overheat (ranking), bearing-replace (ranking), crash-diagnosis (ambiguous) |
| zh        |              510 |          2,976 |              947 |          2,010 |             3,932 |              4,176 |              3,904,544 |              6e-08 | wire-display (ranking), off-topic (unsupported)                                  |
| es        |              685 |          2,977 |            1,314 |          2,022 |             4,108 |              4,176 |              3,904,544 |              6e-08 | crash-diagnosis (ambiguous)                                                      |

The firmware images are 2,462,752 to 2,462,752 bytes at 500K and 3,904,544 to
3,904,544 at 1M, against 8,238,400 for Potion 2M. Peak heap is 3,932 to 4,120
and 3,932 to 4,120 bytes of 73,744 available, and the stack used is 4,176 bytes
of 322,636. No warmed search allocates. The board reproduces `reference.json`
within 9e-08 per component. One limit is missed: the warm search of the Italian
1M takes 773 µs, 1.27 times the 609 µs of Potion, against a limit of 1.25 times.
Warm turns take 2,968 to 2,977 µs against 3,003 µs for Potion. Every other run,
in every language and at both sizes, stays within the limit.

### Missing measurements

- An AI reviewer read the translated test commands, manual queries, passages
  and baseline texts. Each language's review packet omitted 141 general
  retrieval questions and 326 general paragraph records. No native speaker
  reviewed any test split. [Language editions review][r110-review]
- One training seed per grid cell and one board in one session.
- The test splits were already used to score the dedicated editions. The
  choice here was made on validation, but the test cases are not new.
- Retrieval across languages uses the same queries, translated, in each
  language. It is not a measurement of text that mixes two languages.

## Discussion

The shared model keeps most of the quality of the dedicated editions. On test,
in each language, routing of the 500K is within 0.7 points of the dedicated
edition in every language but English, which gains 1.4 points, and Hit@3 is at
most 2.3 points below it, except German, which gains 3.2 points. On the 500K the
intervals contain zero for almost every measure, so the data cannot separate the
shared model from the editions on commands and manuals. On general retrieval,
which is reported separately, the 500K scores 0.7 to 11.4 points below the
dedicated editions across the six languages.

Across languages, the models find the right passage in 41.9% to 53.6% of the
questions in each direction at 500K, more than twice the Potion reference at 64
values and above its full 256 values on average. Chinese is the weakest: in the
500K its questions reach 41.9% to 44.8% over the other languages.

The 1M is not better than the 500K across languages: it is 43.65% against 48.71%
on test. Its Hit@3 on test is higher for Italian (+1.6 points), Chinese (+0.7)
and Spanish (+2.7), equal for French and lower for English and German, and its
routing is lower than the 500K in all six languages. The extra 1.4 MB (3,627,004
against 2,225,776 bytes) buys little, and it adds the one board miss. This is
the hypothesis that the plan recorded, and it holds. The maintainer chose to
publish both sizes anyway.

Three limits keep the evidence modest. Machine translation and AI review can
share a mistake, and the review covered only the records listed above. The
test splits were used before. The seed and the board are single.
Routing accuracy on test is 15.6% to 21.0%, about one command in five, with
esp-agent's default policy.

The decision follows from the maintainer's rule: publish both sizes, with the
misses recorded here and in each `evaluation.json`. The cards show absolute
scores only. A device that serves one language should use the edition of that
language. The model is for single-board computers, or for a microcontroller with
about 2.2 or 3.6 MB of flash to spare.

## References

- [veeso/usem#18][i18]: this study.
- [veeso/esp-agent#109][i109], [#110][i110], [#111][i111]: the earlier shared-model
  issue, the dedicated editions and the family tracker.
- [Release models](../models.md), [releasing](../releasing.md) and
  [specification](../specification.md).
- [The language editions report][r110].

[i18]: https://github.com/veeso/usem/issues/18
[i109]: https://github.com/veeso/esp-agent/issues/109
[i110]: https://github.com/veeso/esp-agent/issues/110
[i111]: https://github.com/veeso/esp-agent/issues/111
[models]: ../models.md
[en1m]: https://huggingface.co/veeso/usem-1m-en/tree/4f355e3469b5578a8e7e2cb7b33680bce4a512c5
[corpus]: https://huggingface.co/datasets/veeso/usem-corpus-multilingual/tree/3408a47b61c6184392eaae164b669b0ff69fe08f
[potion]: https://huggingface.co/minishlab/potion-multilingual-128M/tree/73908c3438cf03b6a01bcb9611d62b23d0726f08
[bert]: https://huggingface.co/google-bert/bert-base-multilingual-uncased/tree/7cbf9a625e29989f6b9c6c2fa68234c304f7e38f
[agent]: https://github.com/veeso/esp-agent/tree/577171a57bcde60c40228ac17c1ec14d73007c4b
[lab]: https://huggingface.co/veeso/usem-lab-multilingual/tree/a61fbe02dd1d051f69e1a56f12faa5b6aa2d38cf
[lab-freeze]: https://huggingface.co/veeso/usem-lab-multilingual/commit/5c6745783008af1538c1d2e57cadefef17e0c7e3
[m5]: https://huggingface.co/veeso/usem-500k-multilingual/tree/c1398d9656747249856ba2fbd6d32a58770d3d14
[m1]: https://huggingface.co/veeso/usem-1m-multilingual/tree/5457ac96982a92460a3e425b4f89162059a7c454
[board5]: https://huggingface.co/veeso/usem-500k-multilingual/blob/c1398d9656747249856ba2fbd6d32a58770d3d14/board.json
[board1]: https://huggingface.co/veeso/usem-1m-multilingual/blob/5457ac96982a92460a3e425b4f89162059a7c454/board.json
[r110]: 2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md
[r110-review]: 2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md#review
