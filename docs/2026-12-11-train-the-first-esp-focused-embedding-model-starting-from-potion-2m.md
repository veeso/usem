<!-- markdownlint-configure-file { "MD013": { "tables": false } } -->

# Train the first ESP-focused embedding model starting from Potion 2M

## Abstract

We asked whether a static embedding model whose vocabulary is tailored to
embedded work can replace English `potion-base-2M` for device commands and
manual search. We froze a licensed split of commands and manual passages,
built a 16,000 × 64 vocabulary from the training text and compared an
untrained transfer of Potion's rows, a fine-tuned one and a distilled student
with Potion. The selected candidate, `c3-embedded-adapted`, packs into
4,340,136 bytes instead of 8,015,136. On the held-out test split its manual
Hit@3 is 3.4 points above Potion and its command routing 0.9 points below,
within the limits, though routing passes by a single command. It meets every
board limit on the ESP32-S3. The gain comes from the vocabulary: fine-tuning
added almost nothing, and the distilled student lost clearly. The candidate is
a research artifact, not a release.

## Introduction

µSEM aims at small static embedding models for microcontrollers. Potion's
29,528 WordPiece entries cover general English, much of which a device never
reads. The question of [veeso/esp-agent#88][i88] is whether a smaller
vocabulary chosen from five embedded sectors (smart home, industrial
maintenance, robotics, edge diagnostics and device configuration), with the
rows adapted to commands and manuals, keeps the quality of Potion on embedded
English. General English is out of scope: its retrieval score is reported and
limits nothing.

## Methods

### Pinned inputs

| Input                                       | Revision                                   | License       |
| ------------------------------------------- | ------------------------------------------ | ------------- |
| `minishlab/potion-base-2M`, the control C0  | `389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da` | MIT           |
| `BAAI/bge-base-en-v1.5`, the teacher        | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | MIT           |
| ESP-IDF documentation, v5.5.6               | `880a203ae603d08a94d06aa01e0d6761958e5e9e` | Apache-2.0    |
| Zephyr documentation, v4.5.0                | `41d10b59730406bbab4ca9f1fbbe9e96aafb4966` | Apache-2.0    |
| ROS 2 documentation                         | `d78ef6bdea448272b9124656598e49ca1d053e02` | CC-BY-4.0     |
| openHAB documentation                       | `ee995ef0b742050520c3f3e4946d9f7ea03af22d` | EPL-2.0       |
| DOE-HDBK-1011, 1013 and 1018, eight volumes | checksums in `sources.lock.json`           | public domain |
| MASSIVE 1.1, `en-US`                        | SHA-256 in `sources.lock.json`             | CC-BY-4.0     |
| SQuAD 1.1 validation, report only           | `7b6d24c440a36b6815f21b70d25016731768db1f` | CC-BY-SA-4.0  |

### Split

The split is published as [`veeso/usem-lab-en-splits`][split] at
`fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd`. Commands are grouped by family
(one intent and one phrasing template) or MASSIVE utterance id, passages by
source document, and each group falls in `train`, `validation` or `test` by a
salted hash (`usem-0.8-en-v1`, 70/15/15). Reserved device names and ten
reserved manual documents appear only in `test`. The frozen esp-agent baseline
texts are excluded. Passages hold at most 128 Potion tokens.

| Split      | Commands | Negatives | Passages | Manual queries | SQuAD questions |
| ---------- | -------: | --------: | -------: | -------------: | --------------: |
| train      |    2,240 |     3,394 |    7,958 |          3,907 |             677 |
| validation |      523 |       767 |    1,621 |            278 |             182 |
| test       |      438 |       745 |    1,860 |            442 |             141 |

A Claude model drafted the authored commands (64 intents), the negatives and
the held-out manual questions. Training queries are section headings. The
maintainer approved the `test` split on 2026-12-11 before it was scored;
`train` and `validation` are unreviewed.

### Candidates

| Candidate               | Vocabulary       | Rows                                   |
| ----------------------- | ---------------- | -------------------------------------- |
| C0                      | Potion, 29,528   | Potion                                 |
| C1 `potion-adapted`     | Potion, 29,528   | Potion, fine-tuned                     |
| C2 `embedded-unadapted` | embedded, 16,000 | Potion rows carried over               |
| C3 `embedded-adapted`   | embedded, 16,000 | C2, fine-tuned                         |
| C4 `embedded-student`   | embedded, 16,000 | distilled from the teacher, fine-tuned |

All have 64 dimensions in F32.

**Vocabulary.** Only embedded training text counts. The five sectors weigh
equally. The vocabulary keeps the special tokens and character pieces, adds up
to 1,000 domain words seen at least 20 times that Potion splits in two or
more pieces, and
fills the rest with Potion tokens ranked by how often they are used. Potion
tokens that never occur are ranked by the cosine of their row to the center of
the embedded text.

**Rows.** C2 copies the Potion row of a kept token and averages the rows of
the pieces for a new word. C4 encodes every token with the teacher, reduces
the vectors to 64 dimensions with PCA and weights them by an estimated token
frequency.

**Training.** 10,183 pairs: two phrasings of one intent, or a section heading
and its passage. `MultipleNegativesRankingLoss`, batches of 2,048 without
duplicates, seed 42, CPU. Learning rate 0.01 or 0.05 and 1 to 3 epochs, tried
for C1, C3 and C4. Training and scoring tokenize text exactly as esp-agent
does, which the Rust fixture check confirms for all four candidates.

### Scores and limits

- **Command routing:** share of commands accepted with the right intent under
  esp-agent's default match policy, with 8 training examples per intent.
- **Wrong actions:** negative commands the policy accepts.
- **Manual Hit@3:** share of questions with their passage among the first
  three of every `validation` and `test` passage.
- **General Hit@3:** SQuAD, reported only.

A candidate qualifies when routing and Hit@3 both exceed 0.95 times C0 and
lose at most 2 points, it makes no more wrong actions than C0, and it passes
every frozen esp-agent baseline case that C0 passes. On the board it must make
no allocation on a warmed search, stay within 1.25 times C0's warm search and
turn means, and keep within the existing baseline ceilings. Size budgets apply
to releases only, so sizes are recorded and gate nothing.

Among C3 and C4 the choice goes to the best validation Hit@3, then the smaller
image, then the lower warm search time. The recipe and the choice were fixed
on validation. The test split was scored once.

### Reproduction

```sh
uv sync
uv run usem-embedded fetch --out sources
uv run usem-embedded build --sources sources --authored authored --out dataset
hf download minishlab/potion-base-2M model.safetensors tokenizer.json \
  --revision 389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da --local-dir potion
uv run usem-embedded vocab --potion potion --dataset dataset --out vocab
uv run usem-embedded rows --potion potion --vocab vocab --out rows
uv run usem-embedded sweep --dataset dataset --vocab vocab --rows rows \
  --out runs --potion potion
uv run usem-embedded score --dataset dataset --lab lab --split test \
  --out lab/scores/test.json --potion potion
```

`authored` is the folder of that name in the dataset repository. Running
`vocab`, `rows` and `sweep` again from the published split reproduced all four
candidates byte for byte on the same Apple M4 Max. Board runs use
`just baseline_s3 <model>` on a local esp-agent `bench` branch.

## Results

### Vocabulary coverage

The embedded vocabulary keeps 15,483 Potion tokens, adds 517 words and drops
14,045 tokens. About 9,827 of its entries occur in the training text.

| Text       | Pieces per word, Potion | Pieces per word, embedded | Unknown rate, Potion | Unknown rate, embedded |
| ---------- | ----------------------: | ------------------------: | -------------------: | ---------------------: |
| train      |                   1.127 |                     1.044 |               0.006% |                 0.006% |
| validation |                   1.115 |                     1.062 |               0.000% |                 0.000% |
| SQuAD      |                   1.090 |                     1.280 |               0.020% |                 0.028% |

### Test

438 commands, 745 negatives, 442 manual questions, 141 SQuAD questions.
Differences are against C0 in points with paired bootstrap 95% intervals.

| Candidate | Routing | Difference         | Wrong actions | Hit@3 | Difference           | General Hit@3 |
| --------- | ------: | ------------------ | ------------: | ----: | -------------------- | ------------: |
| C0        |   20.8% |                    |            12 | 62.2% |                      |         60.3% |
| C1        |   20.5% | -0.2 (-0.9 to 0.5) |            10 | 62.7% | 0.5 (0.0 to 1.1)     |         61.7% |
| C2        |   19.6% | -1.1 (-3.0 to 0.7) |            10 | 66.1% | 3.9 (0.7 to 7.0)     |         61.7% |
| C3        |   19.9% | -0.9 (-2.7 to 0.9) |            10 | 65.6% | 3.4 (0.2 to 6.6)     |         61.7% |
| C4        |   20.8% | 0.0 (-3.7 to 3.4)  |            15 | 54.5% | -7.7 (-12.7 to -2.9) |         51.1% |

C3 qualifies. Its routing needs more than 19.74% and it scores 19.86%, one
command above the line. C2 falls one command below it. C4 loses Hit@3 and
makes more wrong actions.

### Validation

523 commands, 767 negatives, 278 manual questions, 182 SQuAD questions.

| Candidate | Recipe            | Routing | Wrong actions | Hit@3 | General Hit@3 | Qualifies |
| --------- | ----------------- | ------: | ------------: | ----: | ------------: | --------- |
| C0        |                   |   19.1% |            15 | 61.2% |         63.7% | control   |
| C1        | lr 0.05, 1 epoch  |   19.3% |            15 | 61.9% |         63.7% | yes       |
| C2        | none              |   19.1% |            10 | 61.9% |         58.2% | yes       |
| C3        | lr 0.01, 3 epochs |   19.1% |            10 | 62.9% |         58.2% | yes       |
| C4        | lr 0.01, 2 epochs |   20.8% |            17 | 51.4% |         50.5% | no        |

C3 was the only one of C3 and C4 within the limits, so it was selected.

### Disagreements between C3 and C0 on test

- **Manual search:** C3 finds 33 answers that C0 misses and misses 18 that C0
  finds. By sector, Hit@3 rises on device configuration (70.8% to 77.5%), edge
  diagnostics (57.8% to 65.6%) and robotics (62.1% to 66.7%), is unchanged on
  smart home (60.2%) and falls on industrial maintenance (60.2% to 58.0%).
- **Command routing:** C3 gains 7 commands, such as "configure the console for
  57600 baud", and loses 11, such as "the MQTT host for node-k77 is
  mqtt.local". Smart home, the largest group with 198 commands, falls from
  37.9% to 34.8%.
- **Wrong actions:** C3 ignores 4 negatives that C0 acts on, such as "please
  play britney spears", and acts on 2 that C0 ignores, such as "how much time
  to cook pasta".

### Frozen esp-agent baseline

The baseline introduced by [veeso/esp-agent#112][i112] gives the same counts
on the host and, where it was run, on the board.

| Candidate |   Search |    Turns | Failing cases                    | Board   |
| --------- | -------: | -------: | -------------------------------- | ------- |
| C0        | 10 of 12 | 12 of 12 | `motor-overheat`, `wire-display` | run     |
| C1        | 10 of 12 | 12 of 12 | `motor-overheat`, `wire-display` | not run |
| C2        | 11 of 12 | 12 of 12 | `motor-overheat`                 | not run |
| C3        | 11 of 12 | 12 of 12 | `motor-overheat`                 | run     |
| C4        | 11 of 12 | 12 of 12 | `motor-overheat`                 | not run |

No token was lost in the failing queries: C0 and C3 split them into the same
pieces.

### Bytes

| Candidate  | Packed model | Firmware image |
| ---------- | -----------: | -------------: |
| C0         |    8,015,136 |      8,236,880 |
| C1         |    8,015,136 |      8,236,880 |
| C2, C3, C4 |    4,340,136 |      4,561,888 |

### Board

ESP32-S3-WROOM-1-N16R8 at 240 MHz, PSRAM disabled, release build.

| Measure                   |       C0 |       C3 | Limit             |
| ------------------------- | -------: | -------: | ----------------- |
| Warm search per query     |   613 µs |   574 µs | at most 1.25 × C0 |
| Warm turn per line        | 3,031 µs | 3,013 µs | at most 1.25 × C0 |
| Cold search               | 1,505 µs | 1,301 µs | at most 500 ms    |
| Cold turn                 | 2,013 µs | 2,005 µs | at most 500 ms    |
| Peak heap of 73,744 bytes |    4,000 |    4,000 | at most 90%       |
| Scratch                   |      420 |      420 | recorded          |
| Stack used                |    4,112 |    4,112 | at most 75%       |
| Warmed search allocations |        0 |        0 | 0                 |

C3 meets every limit. A turn allocates 1,399 times with both models, which the
limits do not cover.

### Missing measurements

Energy. Board runs of C1, C2 and C4 (C4 did not qualify and the plan ran no
other). Any INT8 or F16 storage. General-English loss limits, which the
[family specification][spec] proposes and this study only reports.

## Discussion

**Decision:** keep `c3-embedded-adapted`, published as
[`veeso/usem-lab-potion-2m-embedded-en`][lab] at
`24153ed1a280396342271b3163d1174b1764e4cb`, as the base for the next
experiments. Do not release it yet.

**What the evidence supports.** A vocabulary of 16,000 entries chosen from
embedded text halves the packed model without a measurable loss on embedded
commands and manuals, and keeps board speed and memory. On test, manual search
is somewhat better than Potion. The validation split shows the same direction
but cannot separate it from noise.

**What it does not support.**

- **That training helps.** C2, with no training, matches C3. Potion's rows are
  large (median norm about 70), so the planned learning rates move them by
  0.5% to 1%. An exploratory run outside the protocol, on validation only, used
  rates from 0.2 to 2.0 for 3 and 10 epochs: routing rose as far as 34%, but
  every run that gained routing also made more wrong actions than C0. A
  recipe that controls wrong actions, for example with negatives in the loss,
  is the open question.
- **That distillation is worse in general.** C4 used one teacher, a simple
  PCA and weighting, and the same small training set.
- **That routing is good.** Every model routes about one command in five
  because the default match policy rejects most commands as uncertain. On
  validation C0's best label is right for 55% of commands while 79% are
  rejected. The scores compare models, not the product experience.

**Limits.** The held-out questions were drafted by a model and approved by one
reviewer. Train and validation are unreviewed. The frozen routing margin is one
command. The vocabulary also fills poorly, as described below. All tables are F32.

**The vocabulary fills poorly.** 6,173 of the 16,000 entries never occur in
the training text. Ranking them by closeness to the embedded text kept 1,577
non-ASCII entries, nearly all single characters of other scripts, and
unrelated English words, while common words such as "north" or "river" were
dropped. Read the result as that of about 9,800 useful entries. A later
vocabulary should limit the filler to pieces that English text can produce.

**What can proceed.**

- [#84][i84] can quantize the candidate tables and Potion on the frozen split.
- [#86][i86] can vary the vocabulary size from the 16,000 selection and its
  coverage statistics; 8,000 and 32,000 entries are untested, and so is
  whether about 10,000 score the same as 16,000.
- [#87][i87] can compare widths using the same split and scores.
- [#89][i89] can start from C3 with C2 as the size-matched control. A release
  still needs the missing measurements above, a decision on the general-English
  limits and more headroom on command routing.

## References

- [veeso/esp-agent#88][i88], the research question
- [veeso/esp-agent#111][i111], the family tracker
- [`veeso/usem-lab-en-splits`][split], the frozen split
- [`veeso/usem-lab-potion-2m-embedded-en`][lab], the candidates and scores
- [µSEM family specification][spec]
- [esp-agent documentation change](https://github.com/veeso/esp-agent/pull/114)

[i84]: https://github.com/veeso/esp-agent/issues/84
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i89]: https://github.com/veeso/esp-agent/issues/89
[i111]: https://github.com/veeso/esp-agent/issues/111
[i112]: https://github.com/veeso/esp-agent/issues/112
[lab]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb
[spec]: ../spec.md
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
