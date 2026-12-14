# µSEM model collection

![logo](./docs/src/logotype-200.png)

µSEM (pronounced microsem) is a family of static embedding models for
microcontrollers. This repository collects the models by parameter count and
language, with the datasets they are made from. Each model and dataset lives on
Hugging Face and appears here as a Git submodule pinned to a specific revision.

The [family specification](docs/src/specification.md) describes the 500K
and 1M targets. The documentation, the release models and the experiment
reports are published at <https://usem.veeso.dev>.
The [esp-agent family tracker](https://github.com/veeso/esp-agent/issues/111)
records research decisions, evidence and the next experiment.

## Hugging Face model registry

Each revision links to the exact commit on Hugging Face.

### Release models

Releases are the supported µSEM editions, kept under `models/`.
**English is the default edition of each size.** Italian, French, German,
Simplified Chinese and Spanish editions come at the same two sizes, each with
its own dataset. Pick µSEM-500K-en when the model must fit in about 700 KB of
flash, and µSEM-1M-en when you can spare 1.3 MB for higher scores. The
[release models page](https://usem.veeso.dev/models.html) compares them.

One multilingual model per size serves all six languages and finds passages
across them. Its size names the editions that were combined, so the tables hold
1,709,696 and 2,781,184 weights, and the packed files are 2.2 and 3.6 MB. It
suits single-board computers better than microcontrollers.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                         | Parameters | Language                                                         | Submodule                                                      | Pinned revision                                                                                                  | Model license |
| ----------------------------------------------------------------------------- | ---------: | ---------------------------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------- |
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en)                     |    512,000 | English                                                          | [models/usem-500k-en](models/usem-500k-en)                     | [`340146f`](https://huggingface.co/veeso/usem-500k-en/commit/340146fd9be3bc1a97259cf9d8daaa8ef3c70d73)           | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)                         |  1,024,000 | English                                                          | [models/usem-1m-en](models/usem-1m-en)                         | [`4f355e3`](https://huggingface.co/veeso/usem-1m-en/commit/4f355e3469b5578a8e7e2cb7b33680bce4a512c5)             | MIT           |
| [µSEM-500K-it](https://huggingface.co/veeso/usem-500k-it)                     |    512,000 | Italian                                                          | [models/usem-500k-it](models/usem-500k-it)                     | [`8fb69bf`](https://huggingface.co/veeso/usem-500k-it/commit/8fb69bf6f021392b54835311f52c394b5af00b9f)           | MIT           |
| [µSEM-1M-it](https://huggingface.co/veeso/usem-1m-it)                         |  1,024,000 | Italian                                                          | [models/usem-1m-it](models/usem-1m-it)                         | [`af6688e`](https://huggingface.co/veeso/usem-1m-it/commit/af6688ede9dec39d2b47e18aa4d1d3acdbf699ac)             | MIT           |
| [µSEM-500K-fr](https://huggingface.co/veeso/usem-500k-fr)                     |    512,000 | French                                                           | [models/usem-500k-fr](models/usem-500k-fr)                     | [`e4a18e6`](https://huggingface.co/veeso/usem-500k-fr/commit/e4a18e61a3e5eca253e16dab372e8521af642c71)           | MIT           |
| [µSEM-1M-fr](https://huggingface.co/veeso/usem-1m-fr)                         |  1,024,000 | French                                                           | [models/usem-1m-fr](models/usem-1m-fr)                         | [`1670438`](https://huggingface.co/veeso/usem-1m-fr/commit/16704389c92b6807c5dd000d765f5859f06ce89b)             | MIT           |
| [µSEM-500K-de](https://huggingface.co/veeso/usem-500k-de)                     |    512,000 | German                                                           | [models/usem-500k-de](models/usem-500k-de)                     | [`1f8289d`](https://huggingface.co/veeso/usem-500k-de/commit/1f8289da733d7c8e99cdac756c45576bf0752afd)           | MIT           |
| [µSEM-1M-de](https://huggingface.co/veeso/usem-1m-de)                         |  1,024,000 | German                                                           | [models/usem-1m-de](models/usem-1m-de)                         | [`5394b6d`](https://huggingface.co/veeso/usem-1m-de/commit/5394b6d933e8358199f0ff4e7f41defe6bc2d1c3)             | MIT           |
| [µSEM-500K-zh](https://huggingface.co/veeso/usem-500k-zh)                     |    512,000 | Simplified Chinese                                               | [models/usem-500k-zh](models/usem-500k-zh)                     | [`40ed248`](https://huggingface.co/veeso/usem-500k-zh/commit/40ed248165271978c048126e986357bc6785cbea)           | MIT           |
| [µSEM-1M-zh](https://huggingface.co/veeso/usem-1m-zh)                         |  1,024,000 | Simplified Chinese                                               | [models/usem-1m-zh](models/usem-1m-zh)                         | [`7a2e2a6`](https://huggingface.co/veeso/usem-1m-zh/commit/7a2e2a6b22ebd2c9ebe8783ccfc3feb41acf8c72)             | MIT           |
| [µSEM-500K-es](https://huggingface.co/veeso/usem-500k-es)                     |    512,000 | Spanish                                                          | [models/usem-500k-es](models/usem-500k-es)                     | [`ecb8d50`](https://huggingface.co/veeso/usem-500k-es/commit/ecb8d50cd07c624e66dd9fe7a5008b5ffdf80427)           | MIT           |
| [µSEM-1M-es](https://huggingface.co/veeso/usem-1m-es)                         |  1,024,000 | Spanish                                                          | [models/usem-1m-es](models/usem-1m-es)                         | [`9196153`](https://huggingface.co/veeso/usem-1m-es/commit/9196153e46541a34dc457de6699167206376406a)             | MIT           |
| [µSEM-500K-multilingual](https://huggingface.co/veeso/usem-500k-multilingual) |  1,709,696 | English, Italian, French, German, Simplified Chinese and Spanish | [models/usem-500k-multilingual](models/usem-500k-multilingual) | [`c1398d9`](https://huggingface.co/veeso/usem-500k-multilingual/commit/c1398d9656747249856ba2fbd6d32a58770d3d14) | MIT           |
| [µSEM-1M-multilingual](https://huggingface.co/veeso/usem-1m-multilingual)     |  2,781,184 | English, Italian, French, German, Simplified Chinese and Spanish | [models/usem-1m-multilingual](models/usem-1m-multilingual)     | [`5457ac9`](https://huggingface.co/veeso/usem-1m-multilingual/commit/5457ac96982a92460a3e425b4f89162059a7c454)   | MIT           |

<!-- markdownlint-enable MD013 -->

### Release datasets

Release datasets hold the data that release models are made from and scored on.
They are kept under `datasets/`. A model can be released only with a release
dataset.

<!-- markdownlint-disable MD013 -->

| Dataset on Hugging Face                                                                    | Records | Language                                                         | Submodule                                                              | Pinned revision                                                                                                             | Dataset license  |
| ------------------------------------------------------------------------------------------ | ------: | ---------------------------------------------------------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| [µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en)                     |  27,240 | English                                                          | [datasets/usem-corpus-en](datasets/usem-corpus-en)                     | [`443c3f8`](https://huggingface.co/datasets/veeso/usem-corpus-en/commit/443c3f8499c4aa95400f0bb449a14103ffb9d14c)           | other (see card) |
| [µSEM-Corpus-it](https://huggingface.co/datasets/veeso/usem-corpus-it)                     |  24,825 | Italian                                                          | [datasets/usem-corpus-it](datasets/usem-corpus-it)                     | [`27899ca`](https://huggingface.co/datasets/veeso/usem-corpus-it/commit/27899ca861e6ece19755c3d38782ac394366e410)           | other (see card) |
| [µSEM-Corpus-fr](https://huggingface.co/datasets/veeso/usem-corpus-fr)                     |  24,966 | French                                                           | [datasets/usem-corpus-fr](datasets/usem-corpus-fr)                     | [`ce6e264`](https://huggingface.co/datasets/veeso/usem-corpus-fr/commit/ce6e2644aa834e2171701168fc75bffc5752e06e)           | other (see card) |
| [µSEM-Corpus-de](https://huggingface.co/datasets/veeso/usem-corpus-de)                     |  25,039 | German                                                           | [datasets/usem-corpus-de](datasets/usem-corpus-de)                     | [`6c186d4`](https://huggingface.co/datasets/veeso/usem-corpus-de/commit/6c186d49536b6c1967b6be13bafd93f0feecc18d)           | other (see card) |
| [µSEM-Corpus-zh](https://huggingface.co/datasets/veeso/usem-corpus-zh)                     |  24,828 | Simplified Chinese                                               | [datasets/usem-corpus-zh](datasets/usem-corpus-zh)                     | [`84c2799`](https://huggingface.co/datasets/veeso/usem-corpus-zh/commit/84c2799c43e523c135af1ea2e8769eeb27ca1cf8)           | other (see card) |
| [µSEM-Corpus-es](https://huggingface.co/datasets/veeso/usem-corpus-es)                     |  24,958 | Spanish                                                          | [datasets/usem-corpus-es](datasets/usem-corpus-es)                     | [`e7daa78`](https://huggingface.co/datasets/veeso/usem-corpus-es/commit/e7daa785c14f9881f56d3b2aac56ca71a521d371)           | other (see card) |
| [µSEM-Corpus-multilingual](https://huggingface.co/datasets/veeso/usem-corpus-multilingual) | 151,853 | English, Italian, French, German, Simplified Chinese and Spanish | [datasets/usem-corpus-multilingual](datasets/usem-corpus-multilingual) | [`3408a47`](https://huggingface.co/datasets/veeso/usem-corpus-multilingual/commit/3408a47b61c6184392eaae164b669b0ff69fe08f) | other (see card) |

<!-- markdownlint-enable MD013 -->

### Experimental models

µSEM Lab artifacts answer a research question and are kept under
`experiments/`. They are never releases.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                                                     |             Parameters | Language                                                         | Submodule                                                                                            | Pinned revision                                                                                                                | Model license |
| --------------------------------------------------------------------------------------------------------- | ---------------------: | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------- |
| [usem-lab-potion-2m-embedded-en](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en)             |              1,024,000 | English                                                          | [experiments/usem-lab-potion-2m-embedded-en](experiments/usem-lab-potion-2m-embedded-en)             | [`24153ed`](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/commit/24153ed1a280396342271b3163d1174b1764e4cb)       | MIT           |
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) |   256,000 to 1,024,000 | English                                                          | [experiments/usem-lab-embedded-en-precision-width](experiments/usem-lab-embedded-en-precision-width) | [`e50b85c`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/e50b85c7e3656999e273310fa2be88d66275969d) | MIT           |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           |   256,000 to 1,024,000 | English                                                          | [experiments/usem-lab-embedded-en-vocab-size](experiments/usem-lab-embedded-en-vocab-size)           | [`f24c263`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/f24c263160b81a381b96a346963cc44fcc8296b3)      | MIT           |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |     256,000 to 512,000 | English                                                          | [experiments/usem-lab-embedded-en-4k-retrain](experiments/usem-lab-embedded-en-4k-retrain)           | [`787550e`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/787550e45fc8a3fb366f7b81d21ba9bc88840f9e)      | MIT           |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   |   512,000 to 1,024,000 | English                                                          | [experiments/usem-lab-embedded-en-shapes](experiments/usem-lab-embedded-en-shapes)                   | [`7bb847d`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/7bb847decfa583b7de50c1f84e5b82ce253d1f14)          | MIT           |
| [usem-lab-language-editions](https://huggingface.co/veeso/usem-lab-language-editions)                     |   512,000 to 1,024,000 | Italian, French, German, Simplified Chinese and Spanish          | [experiments/usem-lab-language-editions](experiments/usem-lab-language-editions)                     | [`322038f`](https://huggingface.co/veeso/usem-lab-language-editions/commit/322038fc3efe6684dc98fb43b55d5643d801e90b)           | MIT           |
| [usem-lab-multilingual](https://huggingface.co/veeso/usem-lab-multilingual)                               | 1,709,696 to 2,781,184 | English, Italian, French, German, Simplified Chinese and Spanish | [experiments/usem-lab-multilingual](experiments/usem-lab-multilingual)                               | [`a61fbe0`](https://huggingface.co/veeso/usem-lab-multilingual/commit/a61fbe02dd1d051f69e1a56f12faa5b6aa2d38cf)                | MIT           |

<!-- markdownlint-enable MD013 -->

## Checkout

Clone the workspace next to your `esp-agent` checkout. To fetch a particular
model once its submodule has been registered, run
`git submodule update --init -- <model-directory>` from the workspace root.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) to set up the tools and run the checks.

## License

This workspace uses the [Apache License 2.0](LICENSE). Each model's license
is listed in the registry and in its Hugging Face model card.
