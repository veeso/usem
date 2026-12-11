# Measure low-precision embedding inference on the ESP32-S3

## Abstract

We compared F16 and two INT8 encodings of the same 16,000 × 64 English embedding
table with F32 on the ESP32-S3. INT8 with one scale per row reduced the packed
model from 4,340,152 to 1,332,152 bytes and the firmware image from 4,562,384 to
1,609,824 bytes. Mean warm search took 519 µs versus 573 µs for F32, with the
same peak heap, stack use and case verdicts. The held-out host scores support
using per-row INT8 in the next shape trials. The candidate still exceeds the
1 MB packed-model target and passes 11 of the 12 board search cases.

## Introduction

The [precision and width study][precision] selected per-row INT8 on host
quality. On the board, it trades fewer flash reads for conversion and scaling
during pooling. [Research issue #85][issue] asks whether that trade fits the
latency and memory budgets while preserving the case verdicts of the same
model in F32.

## Methods

The board comparison used `c3-embedded-adapted` at the pinned [reference
revision][reference]. All four builds used the same aligned tokenizer and
1,024,000 weights. The study also pinned the [precision artifacts and
fixtures][variants] and reused the frozen [English test split][split] from
the host study. [Potion 2M][potion] is the family control. This encoding
experiment used F32 C3 as its same-build control and drew on the earlier
[adaptation experiment][adaptation] for context on Potion 2M.

F16 uses IEEE binary16 with round-to-nearest-even. INT8 divides the maximum
absolute weight in the table or row by 127 to obtain its F32 scale, then
rounds each scaled weight to the nearest even integer in −127 through 127.
Pooling uses F32 accumulation. The per-table loop scales each sum once, while
the per-row loop scales each row as it adds it. The `f16` and `int8` Cargo
features are off by default. All four builds use model image format version 2.

The board runs recorded in [esp-agent PR #115][pr] used an ESP32-S3 rev. v0.2
at 240 MHz with PSRAM disabled, the release profile, esp toolchain 1.100.0.0
and espflash 4.7.0. The workload had 12 search cases over eight sentences
and 12 conversation turns. Before running it, the study fixed limits of
1.25 × F32 for mean warm search and turn latency, F32 plus 1,024 bytes each
for peak heap and stack, and identical verdicts for every case. Cold latency
and allocation counts were recorded without an experiment-specific limit.

The host fixture checks required matching token IDs and a maximum component
error of `1e-5` for the published vectors at widths 16, 32 and 64 where
available. The packer also reproduced the published lower-precision images
byte for byte. At width 128, the checks used [Potion 4M][potion4] and compared
pooling with an F64 decode of each packed table. The host quality figures
come from the earlier study's frozen test run of 438 commands, 745 negative
cases and 442 manual queries. That study required routing and manual Hit@3
above 95% of the F32 reference, no more than a two-point loss on either
metric at width 64, and zero additional wrong actions.

### Reproduction

Run these recipes in an esp-agent checkout at
`b4bb59c9459847ca366d62bcebdabde284595d09`. The download recipe verifies the
pinned input files against SHA-256 checksums. The board recipe flashes the
connected S3 and opens the monitor.

```sh
just download_bench_models
just test_bench "-- --nocapture"
just baseline_sizes_usem_s3
for model in usem-d64-f32 usem-d64-f16 usem-d64-int8-table usem-d64-int8-row usem-d64-f32; do
  just baseline_s3 "$model"
done
```

The [precision manifest][manifest] records the reference weights, tokenizer
and packed lower-precision image checksums. Its F32 image uses version 1.
The version 2 F32 image in this run has a header 16 bytes larger, which
accounts for the difference between the two reports' F32 packed sizes.
The source report gives firmware byte counts, with firmware image checksums
unreported.

## Results

| Board measure                          |           F32 |           F16 | INT8 per table |  INT8 per row |
| -------------------------------------- | ------------: | ------------: | -------------: | ------------: |
| Packed model (bytes)                   |     4,340,152 |     2,292,152 |      1,268,156 |     1,332,152 |
| Firmware flash image (bytes)           |     4,562,384 |     2,527,248 |      1,544,288 |     1,609,824 |
| Peak heap (bytes)                      |         4,000 |         4,000 |          4,000 |         4,000 |
| Stack used (bytes)                     |         4,144 |         4,144 |          4,144 |         4,144 |
| Cold search (µs)                       |         1,282 |         1,177 |          1,051 |         1,063 |
| Mean warm search (µs)                  |           573 |           566 |            516 |           519 |
| Cold turn (µs)                         |         2,008 |         1,982 |          2,002 |         2,012 |
| Mean warm turn (µs)                    |         3,018 |         3,015 |          2,973 |         2,968 |
| Search allocations, first use / warmed |         8 / 0 |         8 / 0 |          8 / 0 |         8 / 0 |
| Turn allocations, first use / warmed   | 1,399 / 1,399 | 1,399 / 1,399 |  1,399 / 1,399 | 1,399 / 1,399 |
| Search cases passed                    |      11 of 12 |      11 of 12 |       11 of 12 |      11 of 12 |
| Turn cases passed                      |      12 of 12 |      12 of 12 |       12 of 12 |      12 of 12 |

All encodings met the board budgets. Every build missed the same
`motor-overheat` search case. An F32 run at the end repeated the initial warm
times. Per-row INT8 saved 3,008,000 packed bytes and 2,952,560 firmware image
bytes. Flash segments are padded to 64 KiB boundaries, so the two savings
differ.

The earlier #88 run on the frozen workload measured Potion 2M at 8,236,880
firmware bytes, 613 µs for warm search and 3,031 µs for warm turns. It used
4,000 bytes of peak heap and 4,112 bytes of stack, and passed 10 of 12 search
cases and 12 of 12 turns. These figures come from the earlier build and
serve as context. The matched comparison for the encoding decision is the
F32 column above. [#88 board measurements][adaptation]

| Host measure                            |      F32 |      F16 | INT8 per table | INT8 per row |
| --------------------------------------- | -------: | -------: | -------------: | -----------: |
| Command routing                         |    19.9% |    19.9% |          19.6% |        19.9% |
| Manual Hit@3                            |    65.6% |    65.6% |          65.8% |        65.8% |
| Wrong actions                           |       10 |       10 |             12 |           10 |
| Largest absolute vector component error | `8.9e-8` | `1.2e-7` |       `6.9e-7` |     `1.2e-7` |

All four encodings stayed within the numerical tolerance. Per-table INT8
failed the host quality gate by taking two additional wrong actions. The
implementation checks cover malformed scales, shapes, lengths and data types.
The minimal loader accepts version 2 F32 and requires repacking version 1
images. [Fixture tests][fixtures] · [Implementation PR][pr]

## Discussion

Carry per-row INT8 into [#86][vocabulary] and [#87][shapes] with F32 as the
control. F16 is the fallback where INT8 fails quality. Per-table INT8 saves
another 63,996 packed bytes but fails the wrong-action limit.

The INT8 builds completed warm searches faster on this workload. The
benchmark measured the whole search, so it leaves the isolated conversion
cost unknown. Fixed-point accumulation was outside the measured comparison
because F32 accumulation met the latency budget. The source also leaves
per-encoding scratch use and energy unmeasured, and reports hardware results
only for the ESP32-S3 and the 16,000 × 64 shape.

Per-row INT8 remains 332,152 bytes above the family target, and the shared
failed search leaves the 12-of-12 release criterion open. [#87][shapes]
still needs to compare 16,000 × 32 with 8,000 × 64 first, then measure the
other shapes in the [family specification][spec]. The pinned Lab reference
and precision fixtures provide inputs for those experiments.

## References

- [veeso/esp-agent#85][issue], the research question
- [veeso/esp-agent#115][pr] and its [pinned board measurements][source]
- [veeso/esp-agent#111][tracker], the family decision
- [µSEM family specification][spec], [precision and width study][precision]
  and [English adaptation study][adaptation]
- [Pinned C3 model and tokenizer][reference], [precision variants][variants],
  [SHA-256 manifest][manifest] and [frozen English split][split]
- [Pinned Potion 2M][potion] and [Potion 4M][potion4]

[adaptation]: 2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md#board
[fixtures]: https://github.com/veeso/esp-agent/blob/b4bb59c9459847ca366d62bcebdabde284595d09/crates/esp-agent-bench/tests/encodings.rs
[issue]: https://github.com/veeso/esp-agent/issues/85
[manifest]: https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/blob/5fc34580094be7c7b2da6e43f489a884649d4e46/manifest.json
[potion]: https://huggingface.co/minishlab/potion-base-2M/tree/389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da
[potion4]: https://huggingface.co/minishlab/potion-base-4M/tree/9b3cff412d30be9ae8603fe10224c224f3401869
[pr]: https://github.com/veeso/esp-agent/pull/115
[precision]: 2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md
[reference]: https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/tree/24153ed1a280396342271b3163d1174b1764e4cb/c3-embedded-adapted
[shapes]: https://github.com/veeso/esp-agent/issues/87
[source]: https://github.com/veeso/esp-agent/blob/b4bb59c9459847ca366d62bcebdabde284595d09/docs/src/usem/index.md#low-precision-tables-on-the-esp32-s3
[spec]: ../specification.md
[split]: https://huggingface.co/datasets/veeso/usem-lab-en-splits/tree/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd
[tracker]: https://github.com/veeso/esp-agent/issues/111
[variants]: https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/tree/5fc34580094be7c7b2da6e43f489a884649d4e46
[vocabulary]: https://github.com/veeso/esp-agent/issues/86
