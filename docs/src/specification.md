# µSEM — Micro Static Embedding Models

µSEM (ASCII spelling `uSEM`, lowercase `usem` in repository names) is a family of static embedding
models for microcontrollers. A firmware author should be able to reserve a
known amount of flash for language support and still match a paraphrased
command or find the right passage in a manual. The goal is a packed model
under **1 MB** (**1.5 MB** for µSEM-1M) that retains **more than 95%** of the pinned English
`potion-base-2M` score on both command routing and manual retrieval.
Milestone 0.8 should measure how much flash each edition saves and identify
the requests that only the larger model handles.

## What we start from

Minish Lab's English `potion-base-2M` already works well in esp-agent. It
passes all 12 search cases and all 12 conversation cases on both the host and
the reference ESP32-S3. Its 29,528 WordPiece entries each have a vector of 64
32-bit values. The weights and compiled vocabulary occupy **7.64 MiB**. The
whole baseline firmware image is **8,235,536 bytes**. A smaller embedding
table leaves more flash for application code, manuals and indexes.
[Pinned Potion revision][potion] · [esp-agent baseline][baseline]

## Which models to build

Target two parameter counts: **µSEM-500K and µSEM-1M**. A 250K member was
planned and dropped by the maintainer on 2026-12-12. Its 4,000 × 64 shape fails
the limits even after retraining ([#117 report][r117]), and the 16 dimension
projection of the [#84 report][r84] failed untrained. 16,000 × 16 and
8,000 × 32 were not trained.
The name rounds the number of learned weights in the embedding table, as
[Model and dataset names](naming.md) explains.
Multiply the vocabulary size by the vector width to get that count.
The model card gives the exact shape, precision and packed size. English
is the default edition of each member.

Compare two ways to shrink the table, separately and together. Tailor the
vocabulary to device commands and manuals so fewer rows cover the terms the
firmware sees. Reduce the embedding dimension so each row stores fewer
values. Either shape change can also use INT8 quantization to reduce bytes
per weight. [Issue #84][i84] tests precision alone on the original Potion
table, comparing F16 and INT8 with F32 before trying a lower-precision
encoding on the smaller models.

| Family member | Approximate weights | Vocabulary entries × values per entry to compare | Shape chosen ([#87 report][r87]) |
| ------------- | ------------------: | ------------------------------------------------ | -------------------------------- |
| µSEM-500K     |             512,000 | 16,000 × 32 · 8,000 × 64                         | 8,000 × 64                       |
| µSEM-1M       |           1,024,000 | 16,000 × 64 · 8,000 × 128                        | 16,000 × 64                      |

**Start with µSEM-500K.** 16,000 × 32 and 8,000 × 64 were compared
([#87 report][r87]). 8,000 × 64 meets every validation and board limit.
16,000 × 32 fails validation at every start and precision tested, so it is
a measured blocker. The same report chooses 16,000 × 64 for µSEM-1M, because
8,000 × 128 retrieves best but misses the peak heap and warm search limits on
the board. 4,000 × 128 was tested and dropped ([#117 report][r117]).
Retraining with the negative commands in the loss left 19 wrong actions on
validation against 10 for the 16,000 entry reference, and the shape also missed
the peak heap and warm search limits on the board. The relevant comparison is
how often each remaining shape finds the right manual passage, how much flash
the complete image takes, and how quickly it answers on the board.

No dedicated member uses more than 16,000 entries. The shared multilingual
models are not covered by this limit, because they combine six vocabularies.
Potion has 29,528 entries and 64
dimensions. A 16,000 entry vocabulary chosen from embedded text already
routes commands within the limits and finds more manual answers than Potion
([#88 report][r88]). Only about 9,800 of its entries occur in the training
text, so a larger vocabulary would mostly add entries the firmware never
reads. For 128 dimensions, train a wider student and compare it with the
narrower candidates. Duplicating columns adds no information. Use the same
licensed training split and record any extra training so its effect is
visible. Apply the same comparison to 1M, where the extra weights should buy
better command or retrieval quality.

For each member, aim for dedicated Italian, French, German, Chinese and
Spanish editions alongside English. Build **one shared six-language model
per size** for firmware that searches across languages. This gives 12 dedicated
editions and two shared images across 500K and 1M. Release English first, test
the method with Italian, then qualify the other editions in the same milestone.
[Shared model][i109] · [Dedicated language editions][i110]

## How a candidate earns a release

Freeze the budgets and scoring rules before tuning. The following tolerances
are proposals. On the existing frozen workload, all three English models must keep
**12/12 search and 12/12 turns** on the host and board. That small suite catches
regressions. A second, held-out set of commands and industrial manuals decides
whether the model works beyond those 24 examples.

- **English quality.** Measure the percentage of commands routed to the correct
  intent and the percentage of manual queries that return a relevant passage
  in the first three hits (Hit@3). On identical held-out inputs, each score
  must exceed **0.95 × the corresponding Potion score**. Also limit the loss
  on each measure to **2 percentage points** for 1M and **3 points** for
  500K. Report general-English retrieval
  separately, with the same loss limits. Count unsupported or ambiguous
  commands that cause a wrong action separately and allow no increase.
- **Language quality.** Judge each dedicated edition on the held-out commands
  and passages of its own language. An edition qualifies when, on those cases:
  it misses no limit against Potion multilingual cut to its first 64 values
  (above 0.95 × its score, the loss limit of its size and no more wrong
  actions); its routing accuracy and its Hit@3 are each at most **5 points**
  below the English release of the same size on the same record ids; it passes
  every board limit below; and its `test` split is reviewed and approved. The
  maintainer approved this rule on 2026-12-12. It replaced the first proposal,
  which compared each edition with the full 256-value Potion multilingual
  model. That reference also refuses both English releases on test (63% and 66%
  Hit@3 against 71%), so it is reported and never blocks. The specification asked
  for human-reviewed data. Only Italian could be reviewed by the maintainer, and
  that review did not happen, so an independent AI reviewer read the test
  commands, queries, passages and baseline texts in each language. The packets
  omitted the general retrieval questions and paragraphs. The AI reviewer
  can share a mistake with the models that translated the text, and no native
  speaker has checked it.
  Every card and the report say which kind of review a language had.
  For the shared models, use a three-point allowance at 500K and a two-point
  allowance at 1M in each language.
  Compare cross-language Hit@3 with a pinned multilingual reference on all
  30 ordered language pairs. Apply the allowance to each direction and report
  those scores separately. Italian-to-English and English-to-Italian search
  can give different results.
- **Board cost.** Compare release builds on the 16 MiB ESP32-S3-WROOM-1-N16R8
  at 240 MHz with PSRAM disabled. Aim for a complete packed model **under
  1 MB (1,000,000 bytes)**, including tokenizer, weights, scales, headers
  and padding. µSEM-500K keeps this ceiling. The maintainer set the ceiling of µSEM-1M to **1.5 MB
  (1,500,000 bytes)** on 2026-12-12. Every dedicated language edition must
  fit in **2 MB (2,000,000 bytes)**. Only the shared multilingual images may
  exceed 2 MB. Require a smaller total firmware
  image than Potion and zero allocations on warmed search. As a
  proposed latency limit, allow 25% above Potion's warm mean on the same
  build and workload, separately for search and turns. The published means
  are 585 µs per query and 2,929 µs per turn. Keep the existing baseline
  ceilings for cold latency, heap and stack. Record complete image bytes,
  peak heap, scratch, stack, allocations and cold and warm timings separately.
  [Board measurements and budgets][baseline]

Freeze licensed data by command family and source document. Keep translations
of a source in the same split. Reserve unseen device names and manual sections.
Record the number of queries, commands and negative cases per split before
training. Use validation data to choose the shape, precision and recipe for
each edition. Score the locked candidate and its reference on the same
held-out cases with identical firmware vocabulary and policy for the language.
Apply the loss limits to observed scores and publish case counts, paired
uncertainty estimates and disagreements. If none qualifies, report the best
candidate and what it missed.

## What each 0.8 issue delivers

Start at the [µSEM family issue, #111][i111]. It tracks decisions for 500K
and 1M, the evidence behind each decision and which issue can move next.
All nine research issues belong to [milestone 0.8][m08].

Before closing an experiment, record what it settled in #111 and link the
measurements. Update the issue that uses the result with the exact input it
can now use and the question it still has to answer. For example, #85 gives
#87 the encoding tested on the S3 and the F32 comparison. Choosing the best
vocabulary and width for each budget still belongs to #87. If a candidate
misses its target, record the shortfall and which trials can still proceed.

The first handoff happens while #88 is open. As soon as its English split
is frozen, add the manifest revision, split identifiers and scoring settings
to #84 and #86. Precision and vocabulary experiments can then start while
English adaptation continues.

The esp-agent mdBook gives the family its own **µSEM family** section, in
`docs/src/usem/index.md`. It describes released models only. Experiment
specifications, data, results and blockers stay in this workspace, in each
experiment report and in the Hugging Face repositories. Link them from the
research issue and from #111.

**R-06 [#84][i84]** — Establish what precision alone buys. Convert the
unchanged Potion table to F16 and INT8, comparing per-table and per-row
scales for INT8. If a smaller encoding meets the English quality goal and
the 1M tolerance on validation data, test it in the first 500K trials.

**R-06 [#85][i85]** — Decide whether the encoding earns its flash saving on
the S3. Measure conversion and pooling against F32, check host/device results
against fixed numerical tolerances and reject malformed images. Record the
opt-in loader support a release will need.

**R-07 [#86][i86]** — Find the cost of vocabulary coverage. Start from the
16,000 entry embedded vocabulary and its selection method, and build 4,000,
8,000 and 16,000 entry vocabularies at width 64. Fill slots that the training
text does not use only with pieces that English text can produce. Hold width
fixed and report INT8 with one scale per row next to F32. Verify token-to-row
alignment, special tokens and continuation pieces. Report unknown words, pieces
per query and retrieval failures on unseen names and technical IDs. Deliver the
tokenizers and aligned tables for the equal-parameter comparisons in #87.

**R-07 [#87][i87]** — Choose the shape for each parameter count. At fixed
vocabulary, measure the effect of width alone. Then compare shapes within
each row of the family table at the same precision. Start at 500K, where
4,000 × 128 is out of the comparison ([#117][i117]). Prefer
the best validation retrieval score among candidates that meet the command,
size and latency limits. Break ties with smaller packed size, then lower
board latency. Rebuild indexes for each model and reject stale identities.
Result ([report][r87]): 8,000 × 64 for 500K and 16,000 × 64 for 1M, both with
the rows of #86 at INT8 with one scale per row. 16,000 × 32 is a measured
blocker, and 8,000 × 128 misses two board limits. The 500K choice makes one
more wrong action than the reference on test, which is an open question for
#89. An index is refused when it was built with another model of equal width,
but a stored prototype is not.

**R-08 [#88][i88]** — First freeze the English splits for #84 and #86.
Starting from pinned Potion, adapt the embeddings to commands and manuals.
Compare against an unadapted candidate at the same shape where available.
Use a size-matched distilled student where a new vocabulary or width needs
learned weights. Retain the recipe that earns its place on validation data.

**R-08 [#89][i89]** — Compare the qualifying English candidates on the board,
publish the first measured release on Hugging Face and establish the release
procedure for subsequent editions.
Done on 2026-12-12: µSEM-500K-en (`usem-500k-en`, `v1`, revision `9104adb`)
and µSEM-1M-en (`usem-1m-en`, `v1`, revision `64a9834`) are published. The 500K
misses the relative routing floor on test (94.5% of Potion's routing) and
answers the `off-topic` board case that Potion refuses. The 1M misses no limit
against Potion on test. Neither misses a board limit. The
[report](experiments/2026-12-12-measure-and-publish-the-first-esp-focused-potion-derivative.md)
has the evidence, and the [procedure](releasing.md) is the one later editions
follow.

**R-08 [#92][i92]** — After the first English release, compare dedicated
English and Italian candidates with a shared bilingual model at matched size.
Report both retrieval directions, accents, morphology, code-switching and IDs.

**R-09 [#109][i109]** — Use the pilot to evaluate one shared six-language
image per size. Publish per-language command and retrieval scores and directional
cross-language results.
Moved to [#18][i18] and done on 2026-12-14. One model per size combines the
vocabularies, rows and data of the six editions: µSEM-500K-multilingual
(26,714 entries, 1,709,696 weights, 2,225,776 bytes) and
µSEM-1M-multilingual (43,456 entries, 2,781,184 weights, 3,627,004 bytes). The
rule was frozen before training: each language is judged against Potion
multilingual at 64 values and against its dedicated edition, and each of the 30
directions against Potion with the loss limit of the size. On test, the 500K
misses two limits and the 1M misses three, and the 1M is not better than the
500K across languages. Both fit the board limits except the warm search of the
Italian 1M. The maintainer published both sizes. The
[report](experiments/2026-12-14-build-one-multilingual-esp-embedding-model-for-six-languages.md)
has the tables.

**R-09 [#110][i110]** — For each English size, qualify the five dedicated
editions against the shared model on the same splits. Give each edition a
verified download or a specific blocker.
Done on 2026-12-13: Italian, French, German, Simplified Chinese and Spanish
editions of both sizes were built by translating µSEM-Corpus-en under the same
record ids and splits, and by aligning each model with the vectors of
µSEM-1M-en. All ten pass every board limit on the ESP32-S3. Only the two
Spanish editions meet every quality limit on test and on validation. The
other eight miss a limit against Potion multilingual or against the English
release, as the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) lists, and none has had a
human review of its test split. The shared model of #109 is not part of this
result.

Start now from the measured baseline in [#61][i61] and [#101][i101].
R-00 ([#81][i81], [#82][i82], [#83][i83]) supplies the broader research
protocol, datasets and benchmark work. Share the 0.8 splits and reports with that work. R-01 through
R-05 can use a released µSEM revision for later classifier, sequence and
generation experiments. The family release can proceed independently of them.

## From a local experiment to a supported model

1. Keep each model in its own Hugging Face Git submodule under `models/` or
   `experiments/` of this workspace, which lives at `../usem/` relative to the
   esp-agent repository.
   For example, `../usem/models/usem-500k-en/` and
   `../usem/models/usem-500k-it/` each track their own Hugging Face model
   repository. Keep the aligned tokenizer and weights, training or conversion
   recipe, provenance and model card with the model.
2. Run every candidate through esp-agent on a **local-only `bench` branch**.
   Keep this branch unpushed. Register local candidates there so
   `just baseline_host`, `just baseline_sizes_s3` and
   `just baseline_s3 <candidate>` exercise the actual tokenizer, loader and
   firmware. Repeat the Potion control on the same revision. Record the
   candidate checksum, split, settings and reproduction commands with the
   results. Compare on validation data as often as needed.
3. When a selected candidate passes the held-out and board checks, publish a
   versioned release in its Hugging Face repository. Include the packed image,
   matched tokenizer and weights, upstream and data licenses, build recipe,
   host/device fixtures, measured limits and known failures. Verify a fresh
   download against its pinned commit and SHA-256 checksums.
4. After publication and maintainer acceptance, add that immutable revision to
   the esp-agent catalog, downloads, benchmark registry and baseline firmware.
   Land any required loader support through the normal project branch. Publish
   the host scores, firmware bytes, board results and offline loading example
   in the mdBook. Keep model files in their Hugging Face repositories.

The parent records the release revision, measurements and esp-agent catalog
entry for every edition shipped. If an edition misses its budget, record the
measured shortfall and the maintainer's decision to retry or defer it before
closing the parent.

[baseline]: https://github.com/veeso/esp-agent/blob/6bc0faef809f4b864c02cdc158067f8ceec8cba7/docs/src/baseline.md
[i61]: https://github.com/veeso/esp-agent/issues/61
[i81]: https://github.com/veeso/esp-agent/issues/81
[i82]: https://github.com/veeso/esp-agent/issues/82
[i83]: https://github.com/veeso/esp-agent/issues/83
[i84]: https://github.com/veeso/esp-agent/issues/84
[i85]: https://github.com/veeso/esp-agent/issues/85
[i86]: https://github.com/veeso/esp-agent/issues/86
[i87]: https://github.com/veeso/esp-agent/issues/87
[i88]: https://github.com/veeso/esp-agent/issues/88
[i89]: https://github.com/veeso/esp-agent/issues/89
[i92]: https://github.com/veeso/esp-agent/issues/92
[i101]: https://github.com/veeso/esp-agent/issues/101
[i109]: https://github.com/veeso/esp-agent/issues/109
[i18]: https://github.com/veeso/usem/issues/18
[i110]: https://github.com/veeso/esp-agent/issues/110
[i111]: https://github.com/veeso/esp-agent/issues/111
[i117]: https://github.com/veeso/esp-agent/issues/117
[m08]: https://github.com/veeso/esp-agent/milestone/2
[potion]: https://huggingface.co/minishlab/potion-base-2M/tree/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da
[r117]: experiments/2026-12-12-test-whether-retraining-makes-a-4000-entry-vocabulary-usable.md
[r84]: experiments/2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md
[r87]: experiments/2026-12-12-find-compact-embedding-dimensions-that-retain-useful-search-quality.md
[r88]: experiments/2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
