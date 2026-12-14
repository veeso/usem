# Release models

Release models are the supported µSEM editions. They are kept under `models/`
in the repository. Each one works without esp-agent, which only suggests them
and uses them in its examples.

## Choose a model

English is the default edition of each size. The five other languages come
at the same two sizes, and each has its own release dataset.

| Language           | 500K                                              | 1M                                            |
| ------------------ | ------------------------------------------------- | --------------------------------------------- |
| English (default)  | [µSEM-500K-en](#µsem-500k-en)                     | [µSEM-1M-en](#µsem-1m-en)                     |
| Italian            | [µSEM-500K-it](#µsem-500k-it)                     | [µSEM-1M-it](#µsem-1m-it)                     |
| French             | [µSEM-500K-fr](#µsem-500k-fr)                     | [µSEM-1M-fr](#µsem-1m-fr)                     |
| German             | [µSEM-500K-de](#µsem-500k-de)                     | [µSEM-1M-de](#µsem-1m-de)                     |
| Simplified Chinese | [µSEM-500K-zh](#µsem-500k-zh)                     | [µSEM-1M-zh](#µsem-1m-zh)                     |
| Spanish            | [µSEM-500K-es](#µsem-500k-es)                     | [µSEM-1M-es](#µsem-1m-es)                     |
| All six languages  | [µSEM-500K-multilingual](#µsem-500k-multilingual) | [µSEM-1M-multilingual](#µsem-1m-multilingual) |

| Model                                             | Parameters | Packed bytes | Firmware image |                 Routing, test |  Hit@3, test | General Hit@3, test |
| ------------------------------------------------- | ---------: | -----------: | -------------: | ----------------------------: | -----------: | ------------------: |
| [µSEM-500K-en](#µsem-500k-en)                     |    512,000 |      666,252 |        890,272 |                        19.63% |       63.35% |              50.35% |
| [µSEM-1M-en](#µsem-1m-en)                         |  1,024,000 |    1,336,624 |      1,610,800 |                        19.86% |       65.84% |              59.57% |
| [µSEM-500K-it](#µsem-500k-it)                     |    512,000 |      662,340 |        889,888 |                        18.78% |       61.54% |              39.01% |
| [µSEM-1M-it](#µsem-1m-it)                         |  1,024,000 |    1,327,148 |      1,551,312 |                        17.37% |       59.73% |              39.01% |
| [µSEM-500K-fr](#µsem-500k-fr)                     |    512,000 |      663,084 |        889,888 |                        18.89% |       61.31% |              48.94% |
| [µSEM-1M-fr](#µsem-1m-fr)                         |  1,024,000 |    1,327,828 |      1,552,032 |                        18.89% |       58.14% |              40.43% |
| [µSEM-500K-de](#µsem-500k-de)                     |    512,000 |      663,888 |        889,888 |                        16.74% |       54.75% |              42.55% |
| [µSEM-1M-de](#µsem-1m-de)                         |  1,024,000 |    1,327,656 |      1,551,760 |                        16.06% |       57.69% |              32.62% |
| [µSEM-500K-zh](#µsem-500k-zh)                     |    512,000 |      651,448 |        889,888 |                        19.72% |       61.76% |              42.55% |
| [µSEM-1M-zh](#µsem-1m-zh)                         |  1,024,000 |    1,320,392 |      1,545,248 |                        19.49% |       62.67% |              41.13% |
| [µSEM-500K-es](#µsem-500k-es)                     |    512,000 |      663,340 |        889,888 |                        19.03% |       60.86% |              45.39% |
| [µSEM-1M-es](#µsem-1m-es)                         |  1,024,000 |    1,328,512 |      1,552,720 |                        19.72% |       61.09% |              43.26% |
| [µSEM-500K-multilingual](#µsem-500k-multilingual) |  1,709,696 |    2,225,776 |      2,462,752 | per language, see its section | per language |        per language |
| [µSEM-1M-multilingual](#µsem-1m-multilingual)     |  2,781,184 |    3,627,004 |      3,904,544 | per language, see its section | per language |        per language |

Pick µSEM-500K-en when the model must fit in about 700 KB of flash. Pick
µSEM-1M-en when you can spare 1.3 MB: it scores higher on every measure here.
Pick the edition of your language when the commands and the manuals are not in
English. Every score is measured on the held-out cases of its own language, so
a score of one language does not compare with a score of another. Firmware
images are the ESP32-S3 baseline example, measured on one board. The
[report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) compares each edition with the English release of the same size.

Pick a multilingual model when one device must serve several of the six
languages or find a passage written in another language. The multilingual
500K uses 3.34–3.42 times the packed bytes of a single dedicated 500K, and the
multilingual 1M uses 2.71–2.75 times the packed bytes of a single dedicated 1M.
They suit single-board computers better than microcontrollers. Their size
names the editions they combine, and the tables hold 1,709,696 and 2,781,184
weights.

The editions are translations. The five language datasets translate
µSEM-Corpus-en under the same record ids and splits, and each model was aligned
with the vectors that µSEM-1M-en gives to the English text. An AI reviewer read
the test commands, queries, passages and baseline texts in each language.
The review packets omitted general retrieval questions and paragraphs.
No native speaker reviewed the test splits.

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

## µSEM-500K-it

![µSEM logo](logotype-200.png)

µSEM-500K-it is an Italian static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-it](https://huggingface.co/veeso/usem-500k-it)                                                                                                                                       |
| Pinned revision         | [`8fb69bf`](https://huggingface.co/veeso/usem-500k-it/commit/8fb69bf6f021392b54835311f52c394b5af00b9f), tag `v1`                                                                                      |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 662,340 bytes                                                                                                                                                                                         |
| Language                | Italian                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-it](https://huggingface.co/datasets/veeso/usem-corpus-it) `v1`, commit [`27899ca`](https://huggingface.co/datasets/veeso/usem-corpus-it/commit/27899ca861e6ece19755c3d38782ac394366e410) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    18.78% |     18.75% |
| Hit@3 on manuals |    61.54% |     57.55% |
| General Hit@3    |    39.01% |     35.16% |
| Wrong actions    | 14 of 741 |  10 of 754 |

On the ESP32-S3, the firmware image is 889,888 bytes with 4,088 bytes of
peak heap, and a warm search takes 629 µs. The translated search cases pass 12 of 12.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-it --revision v1 --local-dir usem-500k-it
(cd usem-500k-it && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-it")
```

The [model README](https://huggingface.co/veeso/usem-500k-it) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-1M-it

![µSEM logo](logotype-200.png)

µSEM-1M-it is an Italian static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-it](https://huggingface.co/veeso/usem-1m-it)                                                                                                                                           |
| Pinned revision         | [`af6688e`](https://huggingface.co/veeso/usem-1m-it/commit/af6688ede9dec39d2b47e18aa4d1d3acdbf699ac), tag `v1`                                                                                        |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,327,148 bytes                                                                                                                                                                                       |
| Language                | Italian                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-it](https://huggingface.co/datasets/veeso/usem-corpus-it) `v1`, commit [`27899ca`](https://huggingface.co/datasets/veeso/usem-corpus-it/commit/27899ca861e6ece19755c3d38782ac394366e410) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    17.37% |     17.94% |
| Hit@3 on manuals |    59.73% |     58.27% |
| General Hit@3    |    39.01% |     31.32% |
| Wrong actions    | 13 of 741 |   9 of 754 |

On the ESP32-S3, the firmware image is 1,551,312 bytes with 4,088 bytes of
peak heap, and a warm search takes 697 µs. The translated search cases pass 12 of 12.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-it --revision v1 --local-dir usem-1m-it
(cd usem-1m-it && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-it")
```

The [model README](https://huggingface.co/veeso/usem-1m-it) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-500K-fr

![µSEM logo](logotype-200.png)

µSEM-500K-fr is a French static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-fr](https://huggingface.co/veeso/usem-500k-fr)                                                                                                                                       |
| Pinned revision         | [`e4a18e6`](https://huggingface.co/veeso/usem-500k-fr/commit/e4a18e61a3e5eca253e16dab372e8521af642c71), tag `v1`                                                                                      |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 663,084 bytes                                                                                                                                                                                         |
| Language                | French                                                                                                                                                                                                |
| Dataset                 | [µSEM-Corpus-fr](https://huggingface.co/datasets/veeso/usem-corpus-fr) `v1`, commit [`ce6e264`](https://huggingface.co/datasets/veeso/usem-corpus-fr/commit/ce6e2644aa834e2171701168fc75bffc5752e06e) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    18.89% |     18.15% |
| Hit@3 on manuals |    61.31% |     55.40% |
| General Hit@3    |    48.94% |     34.07% |
| Wrong actions    | 14 of 741 |  12 of 744 |

On the ESP32-S3, the firmware image is 889,888 bytes with 4,120 bytes of
peak heap, and a warm search takes 603 µs. The translated search cases pass 11 of 12, and fail `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-fr --revision v1 --local-dir usem-500k-fr
(cd usem-500k-fr && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-fr")
```

The [model README](https://huggingface.co/veeso/usem-500k-fr) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-1M-fr

![µSEM logo](logotype-200.png)

µSEM-1M-fr is a French static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-fr](https://huggingface.co/veeso/usem-1m-fr)                                                                                                                                           |
| Pinned revision         | [`1670438`](https://huggingface.co/veeso/usem-1m-fr/commit/16704389c92b6807c5dd000d765f5859f06ce89b), tag `v1`                                                                                        |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,327,828 bytes                                                                                                                                                                                       |
| Language                | French                                                                                                                                                                                                |
| Dataset                 | [µSEM-Corpus-fr](https://huggingface.co/datasets/veeso/usem-corpus-fr) `v1`, commit [`ce6e264`](https://huggingface.co/datasets/veeso/usem-corpus-fr/commit/ce6e2644aa834e2171701168fc75bffc5752e06e) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    18.89% |     19.33% |
| Hit@3 on manuals |    58.14% |     54.32% |
| General Hit@3    |    40.43% |     32.42% |
| Wrong actions    | 16 of 741 |  13 of 744 |

On the ESP32-S3, the firmware image is 1,552,032 bytes with 4,120 bytes of
peak heap, and a warm search takes 620 µs. The translated search cases pass 11 of 12, and fail `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-fr --revision v1 --local-dir usem-1m-fr
(cd usem-1m-fr && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-fr")
```

The [model README](https://huggingface.co/veeso/usem-1m-fr) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-500K-de

![µSEM logo](logotype-200.png)

µSEM-500K-de is a German static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-de](https://huggingface.co/veeso/usem-500k-de)                                                                                                                                       |
| Pinned revision         | [`1f8289d`](https://huggingface.co/veeso/usem-500k-de/commit/1f8289da733d7c8e99cdac756c45576bf0752afd), tag `v1`                                                                                      |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 663,888 bytes                                                                                                                                                                                         |
| Language                | German                                                                                                                                                                                                |
| Dataset                 | [µSEM-Corpus-de](https://huggingface.co/datasets/veeso/usem-corpus-de) `v1`, commit [`6c186d4`](https://huggingface.co/datasets/veeso/usem-corpus-de/commit/6c186d49536b6c1967b6be13bafd93f0feecc18d) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    16.74% |     17.15% |
| Hit@3 on manuals |    54.75% |     50.36% |
| General Hit@3    |    42.55% |     34.07% |
| Wrong actions    | 12 of 741 |   8 of 752 |

On the ESP32-S3, the firmware image is 889,888 bytes with 4,056 bytes of
peak heap, and a warm search takes 636 µs. The translated search cases pass 8 of 12, and fail `motor-overheat`, `wire-display`, `off-topic`, `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-de --revision v1 --local-dir usem-500k-de
(cd usem-500k-de && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-de")
```

The [model README](https://huggingface.co/veeso/usem-500k-de) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-1M-de

![µSEM logo](logotype-200.png)

µSEM-1M-de is a German static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-de](https://huggingface.co/veeso/usem-1m-de)                                                                                                                                           |
| Pinned revision         | [`5394b6d`](https://huggingface.co/veeso/usem-1m-de/commit/5394b6d933e8358199f0ff4e7f41defe6bc2d1c3), tag `v1`                                                                                        |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,327,656 bytes                                                                                                                                                                                       |
| Language                | German                                                                                                                                                                                                |
| Dataset                 | [µSEM-Corpus-de](https://huggingface.co/datasets/veeso/usem-corpus-de) `v1`, commit [`6c186d4`](https://huggingface.co/datasets/veeso/usem-corpus-de/commit/6c186d49536b6c1967b6be13bafd93f0feecc18d) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    16.06% |     16.57% |
| Hit@3 on manuals |    57.69% |     52.88% |
| General Hit@3    |    32.62% |     30.77% |
| Wrong actions    | 14 of 741 |  10 of 752 |

On the ESP32-S3, the firmware image is 1,551,760 bytes with 4,056 bytes of
peak heap, and a warm search takes 659 µs. The translated search cases pass 10 of 12, and fail `motor-overheat`, `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-de --revision v1 --local-dir usem-1m-de
(cd usem-1m-de && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-de")
```

The [model README](https://huggingface.co/veeso/usem-1m-de) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-500K-zh

![µSEM logo](logotype-200.png)

µSEM-500K-zh is a Simplified Chinese static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-zh](https://huggingface.co/veeso/usem-500k-zh)                                                                                                                                       |
| Pinned revision         | [`40ed248`](https://huggingface.co/veeso/usem-500k-zh/commit/40ed248165271978c048126e986357bc6785cbea), tag `v1`                                                                                      |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 651,448 bytes                                                                                                                                                                                         |
| Language                | Simplified Chinese                                                                                                                                                                                    |
| Dataset                 | [µSEM-Corpus-zh](https://huggingface.co/datasets/veeso/usem-corpus-zh) `v1`, commit [`84c2799`](https://huggingface.co/datasets/veeso/usem-corpus-zh/commit/84c2799c43e523c135af1ea2e8769eeb27ca1cf8) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    19.72% |     20.88% |
| Hit@3 on manuals |    61.76% |     52.52% |
| General Hit@3    |    42.55% |     30.77% |
| Wrong actions    | 26 of 742 |  13 of 753 |

On the ESP32-S3, the firmware image is 889,888 bytes with 3,932 bytes of
peak heap, and a warm search takes 501 µs. The translated search cases pass 10 of 12, and fail `motor-overheat`, `off-topic`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Text is read one character at a time, so routing needs example commands in the same wording.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-zh --revision v1 --local-dir usem-500k-zh
(cd usem-500k-zh && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-zh")
```

The [model README](https://huggingface.co/veeso/usem-500k-zh) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-1M-zh

![µSEM logo](logotype-200.png)

µSEM-1M-zh is a Simplified Chinese static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-zh](https://huggingface.co/veeso/usem-1m-zh)                                                                                                                                           |
| Pinned revision         | [`7a2e2a6`](https://huggingface.co/veeso/usem-1m-zh/commit/7a2e2a6b22ebd2c9ebe8783ccfc3feb41acf8c72), tag `v1`                                                                                        |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,320,392 bytes                                                                                                                                                                                       |
| Language                | Simplified Chinese                                                                                                                                                                                    |
| Dataset                 | [µSEM-Corpus-zh](https://huggingface.co/datasets/veeso/usem-corpus-zh) `v1`, commit [`84c2799`](https://huggingface.co/datasets/veeso/usem-corpus-zh/commit/84c2799c43e523c135af1ea2e8769eeb27ca1cf8) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    19.49% |     20.68% |
| Hit@3 on manuals |    62.67% |     52.52% |
| General Hit@3    |    41.13% |     29.67% |
| Wrong actions    | 26 of 742 |  13 of 753 |

On the ESP32-S3, the firmware image is 1,545,248 bytes with 3,932 bytes of
peak heap, and a warm search takes 498 µs. The translated search cases pass 10 of 12, and fail `motor-overheat`, `off-topic`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Text is read one character at a time, so routing needs example commands in the same wording.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-zh --revision v1 --local-dir usem-1m-zh
(cd usem-1m-zh && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-zh")
```

The [model README](https://huggingface.co/veeso/usem-1m-zh) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-500K-es

![µSEM logo](logotype-200.png)

µSEM-500K-es is a Spanish static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-es](https://huggingface.co/veeso/usem-500k-es)                                                                                                                                       |
| Pinned revision         | [`ecb8d50`](https://huggingface.co/veeso/usem-500k-es/commit/ecb8d50cd07c624e66dd9fe7a5008b5ffdf80427), tag `v1`                                                                                      |
| Vocabulary × width      | 8,000 × 64                                                                                                                                                                                            |
| Parameters              | 512,000                                                                                                                                                                                               |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 663,340 bytes                                                                                                                                                                                         |
| Language                | Spanish                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-es](https://huggingface.co/datasets/veeso/usem-corpus-es) `v1`, commit [`e7daa78`](https://huggingface.co/datasets/veeso/usem-corpus-es/commit/e7daa785c14f9881f56d3b2aac56ca71a521d371) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    19.03% |     17.95% |
| Hit@3 on manuals |    60.86% |     59.35% |
| General Hit@3    |    45.39% |     34.07% |
| Wrong actions    | 20 of 740 |  17 of 758 |

On the ESP32-S3, the firmware image is 889,888 bytes with 4,108 bytes of
peak heap, and a warm search takes 602 µs. The translated search cases pass 10 of 12, and fail `off-topic`, `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-es --revision v1 --local-dir usem-500k-es
(cd usem-500k-es && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-es")
```

The [model README](https://huggingface.co/veeso/usem-500k-es) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-1M-es

![µSEM logo](logotype-200.png)

µSEM-1M-es is a Spanish static embedding model for commands and manual search on
microcontrollers. It works without esp-agent, in Python or in any runtime that
reads its files, and firmware can keep `packed.bin` in flash.

| Fact                    | Value                                                                                                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-es](https://huggingface.co/veeso/usem-1m-es)                                                                                                                                           |
| Pinned revision         | [`9196153`](https://huggingface.co/veeso/usem-1m-es/commit/9196153e46541a34dc457de6699167206376406a), tag `v1`                                                                                        |
| Vocabulary × width      | 16,000 × 64                                                                                                                                                                                           |
| Parameters              | 1,024,000                                                                                                                                                                                             |
| Precision               | INT8, one scale per row                                                                                                                                                                               |
| Packed size             | 1,328,512 bytes                                                                                                                                                                                       |
| Language                | Spanish                                                                                                                                                                                               |
| Dataset                 | [µSEM-Corpus-es](https://huggingface.co/datasets/veeso/usem-corpus-es) `v1`, commit [`e7daa78`](https://huggingface.co/datasets/veeso/usem-corpus-es/commit/e7daa785c14f9881f56d3b2aac56ca71a521d371) |
| License                 | MIT                                                                                                                                                                                                   |

Held-out scores, test then validation:

| Measure          |      Test | Validation |
| ---------------- | --------: | ---------: |
| Routing accuracy |    19.72% |     18.15% |
| Hit@3 on manuals |    61.09% |     57.91% |
| General Hit@3    |    43.26% |     35.71% |
| Wrong actions    | 17 of 740 |  16 of 758 |

On the ESP32-S3, the firmware image is 1,552,720 bytes with 4,108 bytes of
peak heap, and a warm search takes 634 µs. The translated search cases pass 11 of 12, and fail `crash-diagnosis`.

Known limits:

- Routing is about one command in five.
- The text is machine translated. AI review excluded general retrieval.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-es --revision v1 --local-dir usem-1m-es
(cd usem-1m-es && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-es")
```

The [model README](https://huggingface.co/veeso/usem-1m-es) has the full tables, the
board configuration and the loader for a microcontroller. The edition came from
the [report](experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md) of
[#110](https://github.com/veeso/esp-agent/issues/110).

## µSEM-500K-multilingual

![µSEM logo](logotype-200.png)

µSEM-500K-multilingual is one static embedding model for English, Italian,
French, German, Simplified Chinese and Spanish. It finds passages across the six
languages. It works without esp-agent, in Python or in any runtime that reads
its files. It suits single-board computers better than microcontrollers, because
the image needs about 2.2 MB of flash.

| Fact                    | Value                                                                                                                                                                                                                               |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-500k-multilingual](https://huggingface.co/veeso/usem-500k-multilingual)                                                                                                                                                 |
| Pinned revision         | [`c1398d9`](https://huggingface.co/veeso/usem-500k-multilingual/commit/c1398d9656747249856ba2fbd6d32a58770d3d14), tag `v1`                                                                                                          |
| Vocabulary × width      | 26,714 × 64                                                                                                                                                                                                                         |
| Parameters              | 1,709,696, and the size in the name is that of the six 500K editions it combines                                                                                                                                                    |
| Precision               | INT8, one scale per row                                                                                                                                                                                                             |
| Packed size             | 2,225,776 bytes                                                                                                                                                                                                                     |
| Languages               | English, Italian, French, German, Simplified Chinese and Spanish                                                                                                                                                                    |
| Dataset                 | [µSEM-Corpus-multilingual](https://huggingface.co/datasets/veeso/usem-corpus-multilingual) `v1`, commit [`3408a47`](https://huggingface.co/datasets/veeso/usem-corpus-multilingual/commit/3408a47b61c6184392eaae164b669b0ff69fe08f) |
| License                 | MIT                                                                                                                                                                                                                                 |

Held-out scores on test, in each language:

| Language | Routing accuracy | Wrong actions | Hit@3 on manuals | General Hit@3 |
| -------- | ---------------: | ------------: | ---------------: | ------------: |
| en       |           21.00% |     13 of 745 |           61.09% |        43.26% |
| it       |           18.78% |      8 of 741 |           60.86% |        34.75% |
| fr       |           18.89% |     16 of 741 |           59.95% |        39.72% |
| de       |           17.20% |     11 of 741 |           57.92% |        31.21% |
| zh       |           19.26% |     20 of 742 |           59.95% |        39.01% |
| es       |           19.72% |     18 of 740 |           59.05% |        44.68% |

Across languages, the mean Hit@3 over the 30 directions of query language and
passage language is 48.71% on test and 42.61% on validation.

On the ESP32-S3, the firmware image is 2,462,752 bytes with 3,932 to 4,120 bytes
of peak heap, and a warm search takes 498 to 720 µs, depending on the language.

Known limits:

- Routing is about one command in five.
- Chinese is the weakest language to search across.
- The text is machine translated, and an AI reviewer read the test splits.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-500k-multilingual --revision v1 --local-dir usem-500k-multilingual
(cd usem-500k-multilingual && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-500k-multilingual")
```

The [model README](https://huggingface.co/veeso/usem-500k-multilingual) has the
full tables, the board configuration and the loader for a microcontroller. The
model came from the
[report](experiments/2026-12-14-build-one-multilingual-esp-embedding-model-for-six-languages.md)
of [#18](https://github.com/veeso/usem/issues/18).

## µSEM-1M-multilingual

![µSEM logo](logotype-200.png)

µSEM-1M-multilingual is one static embedding model for English, Italian, French,
German, Simplified Chinese and Spanish. It finds passages across the six
languages. It works without esp-agent, in Python or in any runtime that reads
its files. It suits single-board computers better than microcontrollers, because
the image needs about 3.6 MB of flash.

| Fact                    | Value                                                                                                                                                                                                                               |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face repository | [veeso/usem-1m-multilingual](https://huggingface.co/veeso/usem-1m-multilingual)                                                                                                                                                     |
| Pinned revision         | [`5457ac9`](https://huggingface.co/veeso/usem-1m-multilingual/commit/5457ac96982a92460a3e425b4f89162059a7c454), tag `v1`                                                                                                            |
| Vocabulary × width      | 43,456 × 64                                                                                                                                                                                                                         |
| Parameters              | 2,781,184, and the size in the name is that of the six 1M editions it combines                                                                                                                                                      |
| Precision               | INT8, one scale per row                                                                                                                                                                                                             |
| Packed size             | 3,627,004 bytes                                                                                                                                                                                                                     |
| Languages               | English, Italian, French, German, Simplified Chinese and Spanish                                                                                                                                                                    |
| Dataset                 | [µSEM-Corpus-multilingual](https://huggingface.co/datasets/veeso/usem-corpus-multilingual) `v1`, commit [`3408a47`](https://huggingface.co/datasets/veeso/usem-corpus-multilingual/commit/3408a47b61c6184392eaae164b669b0ff69fe08f) |
| License                 | MIT                                                                                                                                                                                                                                 |

Held-out scores on test, in each language:

| Language | Routing accuracy | Wrong actions | Hit@3 on manuals | General Hit@3 |
| -------- | ---------------: | ------------: | ---------------: | ------------: |
| en       |           18.95% |     13 of 745 |           60.63% |        48.23% |
| it       |           16.90% |      7 of 741 |           62.44% |        34.75% |
| fr       |           17.28% |     12 of 741 |           59.95% |        42.55% |
| de       |           15.60% |     16 of 741 |           57.47% |        39.01% |
| zh       |           17.63% |     20 of 742 |           60.63% |        38.30% |
| es       |           16.71% |     18 of 740 |           61.76% |        36.88% |

Across languages, the mean Hit@3 over the 30 directions of query language and
passage language is 43.65% on test and 40.16% on validation.

On the ESP32-S3, the firmware image is 3,904,544 bytes with 3,932 to 4,120 bytes
of peak heap, and a warm search takes 510 to 773 µs, depending on the language.

Known limits:

- Routing is about one command in five.
- Chinese is the weakest language to search across.
- The text is machine translated, and an AI reviewer read the test splits.
- Names and identifiers are hard: add the real names as examples.

Download and check it, then load it in Python:

```sh
hf download veeso/usem-1m-multilingual --revision v1 --local-dir usem-1m-multilingual
(cd usem-1m-multilingual && shasum -a 256 -c SHA256SUMS)
```

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("usem-1m-multilingual")
```

The [model README](https://huggingface.co/veeso/usem-1m-multilingual) has the
full tables, the board configuration and the loader for a microcontroller. The
model came from the
[report](experiments/2026-12-14-build-one-multilingual-esp-embedding-model-for-six-languages.md)
of [#18](https://github.com/veeso/usem/issues/18).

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
