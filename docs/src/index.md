# µSEM — Micro Static Embedding Models

![µSEM logotype](logotype-200.png)

µSEM (pronounced microsem) is a family of static embedding models for
microcontrollers. A firmware author reserves a known amount of flash for
language support and still matches a paraphrased command or finds the right
passage in a manual.

If you're new to embeddings, start with [From text to µSEM](getting-started.md).

The family targets µSEM-500K and µSEM-1M. The goal is for each
packed model to stay under 1 MB (1.5 MB for µSEM-1M) and keep more than 95% of the pinned
`potion-base-2M` score on both command routing and manual retrieval. esp-agent
runs them.

Read the [family specification](specification.md), the
[release models](models.md) and the [experiment reports](experiments/index.md).
The code lives in the [GitHub repository](https://github.com/veeso/usem), and
the [esp-agent family tracker](https://github.com/veeso/esp-agent/issues/111)
records research decisions, evidence and the next experiment.

## Release models

Pick µSEM-500K-en when the model must fit in about 700 KB of flash, and
µSEM-1M-en when you can spare 1.3 MB for higher scores. The
[release models page](models.md) compares them.

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                     | Parameters | Language | Pinned revision                                                                                        | Model license |
| --------------------------------------------------------- | ---------: | -------- | ------------------------------------------------------------------------------------------------------ | ------------- |
| [µSEM-500K-en](https://huggingface.co/veeso/usem-500k-en) |    512,000 | English  | [`9f24433`](https://huggingface.co/veeso/usem-500k-en/commit/9f244336ad4afca03670eed4240cb1260a53e46c) | MIT           |
| [µSEM-1M-en](https://huggingface.co/veeso/usem-1m-en)     |  1,024,000 | English  | [`c6a06b2`](https://huggingface.co/veeso/usem-1m-en/commit/c6a06b2964178ca0300ff1d369889454f294f26c)   | MIT           |

<!-- markdownlint-enable MD013 -->

## Experimental models

µSEM Lab artifacts answer a research question and are never releases. Each
one comes from an [experiment report](experiments/index.md).

<!-- markdownlint-disable MD013 -->

| Model on Hugging Face                                                                                     |           Parameters | Language | Pinned revision                                                                                                                | Model license    |
| --------------------------------------------------------------------------------------------------------- | -------------------: | -------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------- |
| [usem-lab-en-splits](https://huggingface.co/datasets/veeso/usem-lab-en-splits)                            |              dataset | English  | [`fe1cb89`](https://huggingface.co/datasets/veeso/usem-lab-en-splits/commit/fe1cb89b2a2ae34fc2c6e22122ed3fd32f2cfdcd)          | other (see card) |
| [usem-lab-potion-2m-embedded-en](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en)             |            1,024,000 | English  | [`24153ed`](https://huggingface.co/veeso/usem-lab-potion-2m-embedded-en/commit/24153ed1a280396342271b3163d1174b1764e4cb)       | MIT              |
| [usem-lab-embedded-en-precision-width](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width) | 256,000 to 1,024,000 | English  | [`5fc3458`](https://huggingface.co/veeso/usem-lab-embedded-en-precision-width/commit/5fc34580094be7c7b2da6e43f489a884649d4e46) | MIT              |
| [usem-lab-embedded-en-vocab-size](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size)           | 256,000 to 1,024,000 | English  | [`b9d9351`](https://huggingface.co/veeso/usem-lab-embedded-en-vocab-size/commit/b9d9351b6186e4a582987ccdb2e5b6f9d83c2967)      | MIT              |
| [usem-lab-embedded-en-4k-retrain](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain)           |   256,000 to 512,000 | English  | [`713eb55`](https://huggingface.co/veeso/usem-lab-embedded-en-4k-retrain/commit/713eb55dc673f71886d91442bda8835435b45608)      | MIT              |
| [usem-lab-embedded-en-shapes](https://huggingface.co/veeso/usem-lab-embedded-en-shapes)                   | 512,000 to 1,024,000 | English  | [`081bc1e`](https://huggingface.co/veeso/usem-lab-embedded-en-shapes/commit/081bc1e2d3df404dd15a0fa9d7dee2db6dc0afaf)          | MIT              |

<!-- markdownlint-enable MD013 -->
