<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Add five language variants to each optimized English embedding model

## Abstract

Firmware authors who deploy in one language need an image tuned for that
language. We translated µSEM-Corpus-en into Italian, French, German,
Simplified Chinese and Spanish under the same record ids and splits, and we
built a 500K and a 1M model for each language by cutting a multilingual
WordPiece vocabulary, starting the rows from Potion multilingual, and fitting
them to the vectors that the English release gives the parallel English text. We
measured all ten on an ESP32-S3 next to the English releases. Every edition
meets every board limit: the firmware images are between 889,888 and 1,552,720
bytes against 8,238,400 for Potion 2M, peak heap is at most 4,120 bytes, a warm
search takes between 498 and 697 µs against 609 µs, and the board reproduces the
fixture vectors within 6e-08 per component. On the held-out test split, three editions
(µSEM-500K-fr and both Spanish editions) meet every quality limit of the release
rule that the maintainer approved on 2026-12-12, and only the Spanish editions
also meet them on validation. The other seven miss one limit each, except
µSEM-1M-it, which misses two: the Hit@3 of the German editions and of the French
and Italian 1M editions is 6 to 9 points below the English release on shared ids
and Italian routing is below the Potion reference, and the Chinese editions
make 26 wrong actions against 10 for the Potion reference. An AI reviewed
part of each test split. No edition has the human review
that the specification asks for. The Italian review that the maintainer was to do
did not happen. The editions share the vector space of µSEM-1M-en, which the
shared six-language model of #109 can use.

## Introduction

The family specification asks for dedicated Italian, French, German, Chinese
and Spanish editions of each optimized member next to the English default
([veeso/esp-agent#110][i110]). A dedicated edition needs a release dataset in its
language, a vocabulary that covers that language in 8,000 or 16,000 entries,
and rows that carry the meaning of the English release. We had no data in those
languages. No native speaker reviewed the test data of any of them.

The research questions are:

- Can a translation of µSEM-Corpus-en, with the splits of the English dataset,
  train editions that stay within a few points of the English release on the same
  record ids?
- Do the ten editions meet the release rule, and the board limits of the
  release procedure?
- Which part of the rule limits them, and what would the next attempt change?

## Methods

### Pinned inputs

| Use                                | Repository                                         | Revision                                   |
| ---------------------------------- | -------------------------------------------------- | ------------------------------------------ |
| Source data                        | [veeso/usem-corpus-en][en-corpus]                  | `443c3f8499c4aa95400f0bb449a14103ffb9d14c` |
| Alignment target and 1M comparison | [veeso/usem-1m-en][en1m]                           | `4f355e3469b5578a8e7e2cb7b33680bce4a512c5` |
| 500K comparison                    | [veeso/usem-500k-en][en500]                        | `340146fd9be3bc1a97259cf9d8daaa8ef3c70d73` |
| Pieces (Apache-2.0)                | [google-bert/bert-base-multilingual-uncased][bert] | `7cbf9a625e29989f6b9c6c2fa68234c304f7e38f` |
| Starting rows and reference (MIT)  | [minishlab/potion-multilingual-128M][potion]       | `73908c3438cf03b6a01bcb9611d62b23d0726f08` |
| Machine translator (Apache-2.0)    | [google/madlad400-3b-mt][madlad]                   | `fa184c675da0b5c9e1c8694fccd4e12e2d422094` |
| Human commands (CC-BY-4.0)         | MASSIVE 1.1 archive                                | `1.1`                                      |
| Packer and firmware                | [veeso/esp-agent][agent]                           | `577171a57bcde60c40228ac17c1ec14d73007c4b` |
| Lab                                | [veeso/usem-lab-language-editions][lab]            | `322038fc3efe6684dc98fb43b55d5643d801e90b` |

The language datasets and the ten models are the repositories of the
[registry](../index.md).

### Datasets

Retained records keep their English ids, splits and links to surviving
passages. MASSIVE commands are not translated, because MASSIVE has the same
5,971 ids in each language. Passages, questions and the translated general
records of `validation` and `test` came from MADLAD-400-3B-MT. Authored
commands, drafted queries and the 33 baseline texts came from Claude Sonnet 5.5.
A check flagged empty, untranslated, identifier-losing and too long or too
short translations, those that stopped at the token limit, and 36 Traditional
characters in `zh`. It does not see a passage that lost a sentence and still
ends normally. By a rough count of sentences, 4 to 7 percent of the validation
passages and 5 to 9 percent of the training passages lost one, and the AI
review repaired the ones in `test`. Five training queries of `zh` and 34 of the
MASSIVE `zh-CN` commands, 7 of them in `test`, still hold Traditional characters. Every
flagged held-out item was translated again by Claude. Items that were correct as they stand, such
as configuration blobs, were read and kept. We removed training commands matching held-out
commands and training passages matching held-out passages after normalization.
Cross-category matches remain. In Italian, the training heading
`About-Actions.rst#000` (“Azioni”) and the test command `massive:14707`
(“azioni”) normalize to the same text.

The language model column counts both Sonnet translations and Opus corrections.

| Language           | Records | Machine translated | Written by a language model | Human (MASSIVE) | Duplicates dropped | Flagged and kept | Packed bytes, 500K and 1M |
| ------------------ | ------: | -----------------: | --------------------------: | --------------: | -----------------: | ---------------: | ------------------------- |
| Italian            |  24,825 |             14,287 |                       4,961 |           5,577 |                401 |                9 | 662,340 and 1,327,148     |
| French             |  24,966 |             14,589 |                       4,663 |           5,714 |                258 |               11 | 663,084 and 1,327,828     |
| German             |  25,039 |             14,069 |                       5,185 |           5,785 |                181 |               11 | 663,888 and 1,327,656     |
| Simplified Chinese |  24,828 |             14,425 |                       4,827 |           5,576 |                394 |                8 | 651,448 and 1,320,392     |
| Spanish            |  24,958 |             14,590 |                       4,664 |           5,704 |                267 |               11 | 663,340 and 1,328,512     |

### Method

The vocabulary is cut from the word pieces of multilingual BERT to the size of
the shape, and the `recipe.json` of each model records how many of its entries
the training text uses. The starting rows use all 256 columns of Potion
multilingual. Ridge regression projects them to 64 dimensions by fitting the
translated training texts to µSEM-1M-en vectors of the parallel English texts.
Only the comparison reference takes the first 64 columns directly.
Adam then aligns the rows with a loss of
one minus the cosine plus ten times the squared difference of the similarity
matrices, then an optional contrastive step of one or three epochs follows. A PCA
of the Potion rows failed on English as a control, so it was not used.

The grid per size was alignment epochs 20, 30, 45 and 60, each followed by no
contrastive step or one or three epochs: 12 runs per size and 24 per
language, chosen on validation. The grid of the plan, 60 and 120 epochs,
missed a limit in all 12 Italian runs on validation. Two more Italian grids
followed, and the grid of 20 to 60 epochs replaced the plan's for every
language before the other four were trained. The logs of all grids are in the
Lab.

### Release rule and board limits

The maintainer approved this rule on 2026-12-12. An edition qualifies only when,
on the held-out cases of its language:

- it misses no limit of the evaluation against Potion multilingual cut to its
  first 64 values: above 0.95 × its score, a loss of at most 3 points (500K) or
  2 points (1M), and no more wrong actions;
- its routing accuracy and its Hit@3 are each at most 5 points below the
  English release of the same size on the same record ids;
- it passes every board limit of the [release procedure](../releasing.md);
- its `test` split is reviewed and the maintainer has approved it.

The 256-value Potion multilingual is reported and never blocks. The
run was chosen on validation, and `test` was scored once per edition after the
choice and the review.

### Review

An AI reviewer (Claude Opus 5.5) read the test commands, queries, passages
and baseline texts, given only the kind, the English text and the translation.
The dataset manifests describe the scope as “test split, every text”. The
counts below cover only the review packets. Each packet omitted the 141
general retrieval questions and 326 general paragraph records in that
language's test split. We have no evidence of a separate review of those texts.

Before the review we planted 40 wrong translations per language, ten each
with a swapped meaning, a wrong intent, a changed number and a wrong term.
We required the reviewer to catch at least 36. The maintainer was to review
the Italian authored commands and queries without the AI verdicts. That
review did not happen.

| Language           | Texts reviewed | Fixes asked | Fixes applied | Planted errors caught, of 40 | Largest reason |
| ------------------ | -------------: | ----------: | ------------: | ---------------------------: | -------------- |
| Italian            |          3,502 |       1,223 |         1,151 |                           39 | meaning (648)  |
| French             |          3,510 |       1,252 |         1,015 |                           40 | meaning (607)  |
| German             |          3,512 |       1,181 |         1,030 |                           40 | meaning (389)  |
| Simplified Chinese |          3,508 |       1,254 |         1,120 |                           40 | meaning (594)  |
| Spanish            |          3,506 |       1,190 |         1,057 |                           40 | meaning (505)  |

Corrections were applied to authored commands, queries and passages. They were not
applied to MASSIVE commands, which people translated, nor to two baseline texts.
No record is marked as reviewed by a human.

### Board

One ESP32-S3 (revision v0.2, 16 MB flash, 240 MHz, PSRAM not enabled) ran, in one
session and in this order, Potion 2M, µSEM-500K-en, µSEM-1M-en, the ten
editions, Potion 2M again, and then each edition with `usem-fixture`. The
firmware is the esp-agent baseline example at `577171a` plus a local branch that
registers the editions. The 12 search cases are the English baseline cases
translated into each language, with the same expectations. The turn cases stay
English for every model, so their time is a cost measure and their pass count says
nothing about quality in the language. The limits are those of step 7 of the
procedure: warm search and warm turn at most 1.25 × Potion's, no allocation on a
warmed search, peak heap at most 90% and stack at most 75%, cold latency at most
500 ms, a smaller image than Potion's, and the fixture within 1e-5.

### Reproduction

To verify the published Italian editions, fetch the pinned Lab with its
binary files. Build directly from that checkout so the checks cover the
original model files and both recorded score files.

```sh
lab=experiments/usem-lab-language-editions
just fetch_model "$lab"
out=$(mktemp -d)
for size in 500k 1m; do
  name="usem-$size-it"
  just usem_embedded release-build --repository "$name" --lab "$lab" --out "$out/$name"
  just usem_embedded release-check --folder "$out/$name"
done
```

For a separate training run, use the pinned English and Italian datasets.
The Italian recipe records the first upload. Only the README changed between
that commit and the registered dataset revision. Put the two English models,
`bert-base-multilingual-uncased` and `potion-multilingual-128M` under
`$models`, each in its own directory named after its repository. Put the
pinned host build of `esp-agent-pack` on the path. The training command
selects on validation. Score the frozen exports on test only after review.
A new training run can differ byte for byte from the pinned Lab.

```sh
run=$(mktemp -d)
english=datasets/usem-corpus-en
dataset=datasets/usem-corpus-it
just usem_embedded edition-train --language it --english "$english" \
  --dataset "$dataset" --models "$models" --out "$run" \
  --dataset-revision 7af4cc403f45e28406b540524ba7836937103f1a
for folder in "$run"/it-v*-d64-int8-row; do
  esp-agent-pack --encoding int8-row "$folder" "$folder/packed.bin"
done
for split in validation test; do
  just usem_embedded edition-score --language it --english "$english" \
    --dataset "$dataset" --models "$models" --lab "$run" \
    --split "$split" --out "$run/scores/it-$split.json"
done
```

The [translation procedure](../releasing.md#a-new-language) describes how
we prepared the data. The board measurements used the local, unpushed
`bench-110` branch in esp-agent with the pinned Lab.

```sh
just download_usem_editions <lab> 322038fc3efe6684dc98fb43b55d5643d801e90b
just use_usem_edition it 500k
just baseline_s3 usem-edition
```

## Results

### Validation

| Edition      | Chosen run     | Routing | Wrong actions |  Hit@3 | Misses on validation                          |
| ------------ | -------------- | ------: | ------------: | -----: | --------------------------------------------- |
| µSEM-500K-it | `align30-c3`   |  18.75% |            10 | 57.55% | none                                          |
| µSEM-1M-it   | `align45-c3`   |  17.94% |             9 | 58.27% | `reference:routing_accuracy`                  |
| µSEM-500K-fr | `align30-c3`   |  18.15% |            12 | 55.40% | `english:hit_at_3`                            |
| µSEM-1M-fr   | `align45-none` |  19.33% |            13 | 54.32% | `english:hit_at_3`                            |
| µSEM-500K-de | `align30-c3`   |  17.15% |             8 | 50.36% | `english:hit_at_3`                            |
| µSEM-1M-de   | `align20-c3`   |  16.57% |            10 | 52.88% | `english:hit_at_3`                            |
| µSEM-500K-zh | `align30-c3`   |  20.88% |            13 | 52.52% | `reference:wrong_actions`, `english:hit_at_3` |
| µSEM-1M-zh   | `align30-c3`   |  20.68% |            13 | 52.52% | `reference:wrong_actions`, `english:hit_at_3` |
| µSEM-500K-es | `align20-c1`   |  17.95% |            17 | 59.35% | none                                          |
| µSEM-1M-es   | `align20-c1`   |  18.15% |            16 | 57.91% | none                                          |

The Italian editions were trained again after the review corrected the test
text, so their chosen runs are those of the final data. The other editions
were chosen before it. Validation questions are ranked against the passages of
the other splits, including `test`, so the review changed their validation
Hit@3 by at most 1.1 points (fr 500K 56.12 to 55.40, de 500K 49.28 to 50.36,
es 500K 58.63 to 59.35), and no verdict on validation changed. The runs were
not chosen again on the final data.

### Test, scored once

| Edition      | Routing | Wrong actions |  Hit@3 | General Hit@3 | Routing against English, points | Hit@3 against English, points |
| ------------ | ------: | ------------: | -----: | ------------: | ------------------------------: | ----------------------------: |
| µSEM-500K-it |  18.78% |            14 | 61.54% |        39.01% |             -0.2 (-3.5 to +2.8) |           -1.8 (-6.3 to +2.7) |
| µSEM-1M-it   |  17.37% |            13 | 59.73% |        39.01% |             -1.9 (-4.9 to +1.2) |          -6.1 (-10.6 to -1.6) |
| µSEM-500K-fr |  18.89% |            14 | 61.31% |        48.94% |             -0.7 (-3.9 to +2.5) |           -2.0 (-6.3 to +2.3) |
| µSEM-1M-fr   |  18.89% |            16 | 58.14% |        40.43% |             -0.9 (-4.2 to +2.5) |          -7.7 (-12.2 to -3.2) |
| µSEM-500K-de |  16.74% |            12 | 54.75% |        42.55% |             -2.5 (-5.7 to +0.7) |          -8.6 (-13.6 to -3.6) |
| µSEM-1M-de   |  16.06% |            14 | 57.69% |        32.62% |             -3.4 (-6.7 to -0.5) |          -8.1 (-12.7 to -3.6) |
| µSEM-500K-zh |  19.72% |            26 | 61.76% |        42.55% |             +0.2 (-3.2 to +3.7) |           -1.6 (-6.3 to +3.2) |
| µSEM-1M-zh   |  19.49% |            26 | 62.67% |        41.13% |             -0.2 (-3.7 to +3.0) |           -3.2 (-7.9 to +1.6) |
| µSEM-500K-es |  19.03% |            20 | 60.86% |        45.39% |             -0.7 (-4.2 to +2.8) |           -2.5 (-7.0 to +2.0) |
| µSEM-1M-es   |  19.72% |            17 | 61.09% |        43.26% |             -0.2 (-3.5 to +3.0) |           -4.8 (-9.1 to -0.5) |

The English release, scored on the same cases of each language:

| Language           | Cases                                    | English 500K routing, wrong, Hit@3 | English 1M routing, wrong, Hit@3 |
| ------------------ | ---------------------------------------- | ---------------------------------- | -------------------------------- |
| Italian            | 426 commands, 741 negatives, 442 queries | 19.01%, 11, 63.35%                 | 19.25%, 10, 65.84%               |
| French             | 434 commands, 741 negatives, 442 queries | 19.59%, 11, 63.35%                 | 19.82%, 10, 65.84%               |
| German             | 436 commands, 741 negatives, 442 queries | 19.27%, 11, 63.35%                 | 19.50%, 10, 65.84%               |
| Simplified Chinese | 431 commands, 742 negatives, 442 queries | 19.49%, 11, 63.35%                 | 19.72%, 10, 65.84%               |
| Spanish            | 431 commands, 740 negatives, 442 queries | 19.72%, 10, 63.35%                 | 19.95%, 9, 65.84%                |

The two references of each language, which do not depend on the size:

| Language           | Split      | Potion multilingual at 64 values: routing, wrong, Hit@3, general | At 256 values: routing, wrong, Hit@3, general |
| ------------------ | ---------- | ---------------------------------------------------------------- | --------------------------------------------- |
| Italian            | validation | 18.95%, 11, 32.01%, 45.60%                                       | 23.79%, 47, 54.32%, 57.69%                    |
| Italian            | test       | 20.89%, 27, 45.25%, 44.68%                                       | 25.12%, 46, 64.03%, 65.25%                    |
| French             | validation | 16.37%, 29, 37.41%, 39.56%                                       | 20.32%, 47, 56.83%, 56.04%                    |
| French             | test       | 15.67%, 29, 46.15%, 43.97%                                       | 22.12%, 37, 65.84%, 62.41%                    |
| German             | validation | 13.87%, 26, 36.33%, 47.80%                                       | 22.35%, 58, 52.88%, 57.14%                    |
| German             | test       | 12.61%, 28, 42.76%, 53.19%                                       | 18.12%, 57, 60.41%, 70.21%                    |
| Simplified Chinese | validation | 16.47%, 8, 38.49%, 42.86%                                        | 25.30%, 22, 56.12%, 53.30%                    |
| Simplified Chinese | test       | 14.15%, 10, 46.83%, 46.10%                                       | 21.35%, 40, 64.48%, 63.12%                    |
| Spanish            | validation | 16.17%, 34, 37.05%, 46.15%                                       | 22.09%, 52, 57.55%, 57.14%                    |
| Spanish            | test       | 16.24%, 32, 44.12%, 46.10%                                       | 22.51%, 52, 62.90%, 70.21%                    |

The limits that each edition misses:

| Edition      | Misses on validation                          | Misses on test                                   |
| ------------ | --------------------------------------------- | ------------------------------------------------ |
| µSEM-500K-it | none                                          | `reference:routing_accuracy`                     |
| µSEM-1M-it   | `reference:routing_accuracy`                  | `reference:routing_accuracy`, `english:hit_at_3` |
| µSEM-500K-fr | `english:hit_at_3`                            | none                                             |
| µSEM-1M-fr   | `english:hit_at_3`                            | `english:hit_at_3`                               |
| µSEM-500K-de | `english:hit_at_3`                            | `english:hit_at_3`                               |
| µSEM-1M-de   | `english:hit_at_3`                            | `english:hit_at_3`                               |
| µSEM-500K-zh | `reference:wrong_actions`, `english:hit_at_3` | `reference:wrong_actions`                        |
| µSEM-1M-zh   | `reference:wrong_actions`, `english:hit_at_3` | `reference:wrong_actions`                        |
| µSEM-500K-es | none                                          | none                                             |
| µSEM-1M-es   | none                                          | none                                             |

`reference:` is a limit against Potion multilingual at 64 values and `english:`
is the limit against the English release of the same size, 5 points on routing
and on Hit@3. Only the two Spanish editions meet every quality limit on
both splits. µSEM-500K-fr meets them on test and misses `english:hit_at_3` on
validation, and the intervals against English contain zero for routing
in every edition except µSEM-1M-de. Every edition keeps more routing than the
Potion reference at 64 values on test, except the Italian ones, and has a Hit@3
between 12 and 17 points above it. Against the full 256-value Potion, Hit@3 is
lower for every edition, as the table says, and the editions are far smaller.

### Board

| Edition      | Firmware image | Peak heap | Warm search | Cold search | Warm turn | Cold turn | Search cases | Fixture difference |
| ------------ | -------------: | --------: | ----------: | ----------: | --------: | --------: | -----------: | -----------------: |
| Potion 2M    |      8,238,400 |     4,000 |      609 µs |    1,528 µs |  3,003 µs |  1,994 µs |     10 of 12 |                    |
| µSEM-500K-it |        889,888 |     4,088 |      629 µs |    1,367 µs |  2,970 µs |  2,020 µs |     12 of 12 |            6.0e-08 |
| µSEM-1M-it   |      1,551,312 |     4,088 |      697 µs |    1,530 µs |  2,974 µs |  2,023 µs |     12 of 12 |            6.0e-08 |
| µSEM-500K-fr |        889,888 |     4,120 |      603 µs |    1,105 µs |  3,020 µs |  2,023 µs |     11 of 12 |            3.0e-08 |
| µSEM-1M-fr   |      1,552,032 |     4,120 |      620 µs |    1,171 µs |  3,011 µs |  2,017 µs |     11 of 12 |            6.0e-08 |
| µSEM-500K-de |        889,888 |     4,056 |      636 µs |    1,260 µs |  3,008 µs |  2,017 µs |      8 of 12 |            6.0e-08 |
| µSEM-1M-de   |      1,551,760 |     4,056 |      659 µs |    1,386 µs |  2,994 µs |  2,020 µs |     10 of 12 |            6.0e-08 |
| µSEM-500K-zh |        889,888 |     3,932 |      501 µs |      938 µs |  2,959 µs |  2,015 µs |     10 of 12 |            6.0e-08 |
| µSEM-1M-zh   |      1,545,248 |     3,932 |      498 µs |      941 µs |  2,961 µs |  2,010 µs |     10 of 12 |            3.0e-08 |
| µSEM-500K-es |        889,888 |     4,108 |      602 µs |    1,110 µs |  3,013 µs |  2,017 µs |     10 of 12 |            6.0e-08 |
| µSEM-1M-es   |      1,552,720 |     4,108 |      634 µs |    1,239 µs |  3,012 µs |  2,020 µs |     11 of 12 |            3.0e-08 |

Every edition meets every limit of the procedure. The two Potion runs agree
within 0.05%. The editions that fail search cases fail
`crash-diagnosis` (an ambiguity case, in fr, de and es), `motor-overheat`,
`wire-display` and `off-topic`. A turn case, `paraphrase-put-on`, fails for the
Italian and Chinese editions because the turn text is English.

### Chinese

The firmware splits Chinese into single characters. In the training text
6,346 entries are used, so a 16,000-entry vocabulary holds 8,179 filler
entries. µSEM-1M-zh scores 62.67% Hit@3 and
19.49% routing on test, against
61.76% and 19.72% for µSEM-500K-zh, and
both make 26 wrong actions. The second 8,000 rows add almost nothing.

### Missing measurements

- No person reviewed any test split. The Italian review that was planned did not
  happen, so we cannot say how far the AI review can be trusted.
- The shared six-language model and cross-language retrieval are not measured.
- No second seed and no second board. Energy is not measured.
- The scores of the Italian editions after the review are the only ones; the
  scores before it are in the Lab runs and are not compared.

## Discussion

**What the evidence supports.** A translation of the English dataset and an
alignment with the English release give editions that keep routing within
3.4 points of English on test, and keep Hit@3 within 1.6 to 8.6 points of it.
Every edition fits the board limits, with images 5 to 9 times smaller than
Potion's. The two Spanish editions meet every quality limit. The others do not,
and the most common limit is Hit@3 on manuals, the one where the translated
passages differ most from the English text the target vectors came from.

**Why some editions miss.** German loses most (8 to 9 points of Hit@3 against
English on test, 12 on validation) and has the lowest Hit@3 of the ten. We did
not test why. Long German compounds cut into many pieces are one candidate.
The Chinese editions make 26 wrong actions on 742 negative commands against 10
for the Potion reference. Chinese is read one character at a time, so an unrelated
command may share characters with an intent, which we did not test either. The
Italian 1M edition misses two limits on test.

**What limits the conclusion.** Machine-translated manuals favour a model that
was trained on the same translator's text, so the scores may overstate the
quality on manuals that people wrote. One family of models translated the
authored commands and reviewed part of the test data, so both can share a
mistake. The reviewer asked for corrections of about a third of the texts, showing how
much the first translation was wrong. The review is weaker than the human review
that the specification asks for, and for Italian we have no human check at all.
The scores come from one seed and one board.

**General text.** Retrieval of the translated general questions is far below
the English release.

**What follows.** The maintainer asked on 2026-12-13 to publish all ten
editions despite the misses, ahead of a planned rework of the family. The cards
show the numbers only, and the misses are in this report. The next attempt should first try a better Hit@3 for German, French
and Italian, for example by choosing the vocabulary with the manuals' words,
and a character-aware vocabulary for Chinese. It should add a review by native
speakers before any edition is called qualified. The inputs of
[#109][i109] are the pinned vocabularies, the rows aligned in the space of
µSEM-1M-en, the dataset revisions, and the per-language scores of this report.

## References

- [veeso/esp-agent#110][i110]: this study.
- [veeso/esp-agent#109][i109]: the shared six-language model.
- [veeso/esp-agent#111][i111]: the umbrella issue.
- [Release models](../models.md), [releasing](../releasing.md) and
  [specification](../specification.md).
- [The report of the English releases][r89].

[i109]: https://github.com/veeso/esp-agent/issues/109
[i110]: https://github.com/veeso/esp-agent/issues/110
[i111]: https://github.com/veeso/esp-agent/issues/111
[en-corpus]: https://huggingface.co/datasets/veeso/usem-corpus-en/tree/443c3f8499c4aa95400f0bb449a14103ffb9d14c
[en1m]: https://huggingface.co/veeso/usem-1m-en/tree/4f355e3469b5578a8e7e2cb7b33680bce4a512c5
[en500]: https://huggingface.co/veeso/usem-500k-en/tree/340146fd9be3bc1a97259cf9d8daaa8ef3c70d73
[bert]: https://huggingface.co/google-bert/bert-base-multilingual-uncased/tree/7cbf9a625e29989f6b9c6c2fa68234c304f7e38f
[potion]: https://huggingface.co/minishlab/potion-multilingual-128M/tree/73908c3438cf03b6a01bcb9611d62b23d0726f08
[madlad]: https://huggingface.co/google/madlad400-3b-mt/tree/fa184c675da0b5c9e1c8694fccd4e12e2d422094
[agent]: https://github.com/veeso/esp-agent/tree/577171a57bcde60c40228ac17c1ec14d73007c4b
[lab]: https://huggingface.co/veeso/usem-lab-language-editions/tree/322038fc3efe6684dc98fb43b55d5643d801e90b
[r89]: 2026-12-12-measure-and-publish-the-first-esp-focused-potion-derivative.md
