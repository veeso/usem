# Release models

Release models are the supported µSEM editions. They are kept under `models/`
in the repository. Each one works without esp-agent, which only suggests them
and uses them in its examples.

## Choose a model

| Model                         | Parameters | Packed bytes | Firmware image | Routing, test | Hit@3, test | General English Hit@3, test |
| ----------------------------- | ---------: | -----------: | -------------: | ------------: | ----------: | --------------------------: |
| [µSEM-500K-en](#µsem-500k-en) |    512,000 |      666,252 |        890,272 |        19.63% |      63.35% |                      50.35% |
| [µSEM-1M-en](#µsem-1m-en)     |  1,024,000 |    1,336,624 |      1,610,800 |        19.86% |      65.84% |                      59.57% |

Pick µSEM-500K-en when the model must fit in about 700 KB of flash. Pick
µSEM-1M-en when you can spare 1.3 MB: it scores higher on every measure here.
Firmware images are the ESP32-S3 baseline example, measured on one board.

## µSEM-500K-en

![µSEM logo](logotype-200.png)

µSEM-500K-en is an English static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-en](https://huggingface.co/veeso/usem-500k-en)                                                                                                                                       |
| Pinned revision         | [`a4fac87`](https://huggingface.co/veeso/usem-500k-en/commit/a4fac871bc44ea8924651e575a352d17c3a3dd61), after tag `v1`                                                                                |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 666,252 bytes                                                                                                                                                                                         |
| Language                | English                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en) `v1`, commit [`443c3f8`](https://huggingface.co/datasets/veeso/usem-corpus-en/commit/443c3f8499c4aa95400f0bb449a14103ffb9d14c) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure               |      Test | Validation |
| --------------------- | --------: | ---------: |
| Routing accuracy      |    19.63% |     18.74% |
| Hit@3 on manuals      |    63.35% |     62.23% |
| General English Hit@3 |    50.35% |     53.85% |
| Wrong actions         | 11 of 745 |   8 of 767 |

On the ESP32-S3, the firmware image is 890,272 bytes with 4,000 bytes of
peak heap, and a warm search takes 513 µs.

Known limits:

- Routing is about one command in five, and general English is weak.
- It answers the `off-topic` search case on the board, so firmware needs its own
  relevance threshold.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-en --revision v1 --local-dir usem-500k-en
(cd usem-500k-en && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-en")
```

The [model README](https://huggingface.co/veeso/usem-500k-en) has the full tables, the
board configuration and the loader for a microcontroller. The release came from
the reports of [#88](experiments/2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md),
[#84](experiments/2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md),
[#85](experiments/2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md),
[#86](experiments/2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md),
[#87](experiments/2026-12-12-find-compact-embedding-dimensions-that-retain-useful-search-quality.md) and
[#89](experiments/2026-12-12-measure-and-publish-the-first-esp-focused-potion-derivative.md).

## µSEM-1M-en

![µSEM logo](logotype-200.png)

µSEM-1M-en is an English static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-en](https://huggingface.co/veeso/usem-1m-en)                                                                                                                                           |
| Pinned revision         | [`870bce0`](https://huggingface.co/veeso/usem-1m-en/commit/870bce0e392e88986eb7989dac07f8559f63d75d), after tag `v1`                                                                                  |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,336,624 bytes                                                                                                                                                                                       |
| Language                | English                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en) `v1`, commit [`443c3f8`](https://huggingface.co/datasets/veeso/usem-corpus-en/commit/443c3f8499c4aa95400f0bb449a14103ffb9d14c) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure               |      Test | Validation |
| --------------------- | --------: | ---------: |
| Routing accuracy      |    19.86% |     18.93% |
| Hit@3 on manuals      |    65.84% |     62.59% |
| General English Hit@3 |    59.57% |     53.85% |
| Wrong actions         | 10 of 745 |  10 of 767 |

On the ESP32-S3, the firmware image is 1,610,800 bytes with 4,000 bytes of
peak heap, and a warm search takes 522 µs.

Known limits:

- Routing is about one command in five, and general English is not better
  than the 500K model's on validation.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-en --revision v1 --local-dir usem-1m-en
(cd usem-1m-en && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-en")
```

The [model README](https://huggingface.co/veeso/usem-1m-en) has the full tables, the
board configuration and the loader for a microcontroller. The release came from
the reports of [#88](experiments/2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md),
[#84](experiments/2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md),
[#85](experiments/2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md),
[#86](experiments/2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md),
[#87](experiments/2026-12-12-find-compact-embedding-dimensions-that-retain-useful-search-quality.md) and
[#89](experiments/2026-12-12-measure-and-publish-the-first-esp-focused-potion-derivative.md).

## What each release documents

Each release gets its own section on this page with these facts:

- the Hugging Face repository and the pinned revision;
- the vocabulary size by vector width, and the parameter count;
- the precision and the packed size in bytes;
- the language;
- the purpose and the logo;
- how to use it, with the download and verify commands;
- the known limits;
- the held-out quality, as absolute scores;
- the firmware bytes, the peak RAM and the board timings;
- the release dataset and its pinned revision;
- the license;
- the experiment reports the release came from.
