# How we build and test µSEM models

Suppose I take the embedding table from our first English experiment and
store each number in a single byte. I can work out the size of the table
on paper. But how do I find out whether “switch off the kitchen lights”
still matches the right command? And how much flash does the whole model
take once I include the tokenizer?

That's what we built `usem-embedded` for. It's the Python command we run
on a development machine to prepare data, train tables and compare
candidates. We use `just` to run it and `uv` to install the dependencies
from the repository's lockfile.

```sh
just setup
just usem_embedded --help
```

Run those commands from the µSEM checkout. The command-line code lives
in [`tools/usem_embedded`][python-source].

If you're wondering what the rows in that table represent, start with
[From text to µSEM](getting-started.md).

## Where do the examples come from?

The first thing I need is a set of commands and questions with known
answers. `fetch` gets the exact source revisions recorded by the tool.
For the English experiment that includes ESP-IDF, Zephyr, ROS 2 and
openHAB docs, US Department of Energy handbooks, and the MASSIVE and
SQuAD datasets. The tool uses Git for documentation repositories,
the Hugging Face Hub client to get SQuAD, and SHA-256 checksums to
verify the MASSIVE archive and the handbook PDFs.

Then `build` reads those sources and our own command templates and manual
questions. We use pypdf to read the handbooks and PyYAML to read the
templates. The tool writes one JSON record per line for commands,
passages and questions, along with a manifest that records counts,
checksums and scoring settings.

Why split the data by command family and source document? If I train on
one phrasing of a template and test on another with only the room name
changed, I learn very little about how the model handles a new request.
Keeping whole groups together gives us a better test. We also set aside
some device names and documents, and keep SQuAD as a separate check on
general English. The first experiment records the inputs and the full
reproduction commands. [Read the English experiment][english].

## How do we go from examples to a model?

The `vocab` command starts with Minish Lab's Potion 2M and counts the
pieces it uses on the training text. Hugging Face Tokenizers handles
WordPiece, the algorithm Potion uses to split words into smaller
pieces. We use it to build the new tokenizer and record which ID each
piece gets. That ID has to point to the same piece in the embedding
table. If the IDs move and the rows stay put, a query can get a vector
for an entirely different set of words.

`rows` writes two starting tables. One copies the rows we can reuse from
Potion and averages existing pieces to initialize newly added words.
The other follows the Model2Vec method. It uses Hugging Face Transformers
to run BAAI's BGE Base English v1.5 as a teacher, then uses scikit-learn
to reduce the teacher's vectors to fit in the static table. The tool
implements this step itself. We use Model2Vec in a test that compares
our Python embeddings with its output for the original Potion model.
[Model2Vec][model2vec] · [BGE Base English v1.5][bge]

`train` runs one recipe on the CPU using Sentence Transformers and
PyTorch. It loads pairs from the training split into a Hugging Face
Datasets object. For a pair of requests for the same action, training
brings the two vectors closer together. Other pairs in the same batch
supply competing matches. `sweep` tries different learning rates and
numbers of passes over the data. It scores the results on validation
and exports the chosen recipe for each candidate. The export keeps
`tokenizer.json` next to
`model.safetensors`, the file that holds its weights. It also includes
the recipe and `reference.json`, with token IDs and vectors that we can
check against Rust. [Sentence Transformers][sentence-transformers]

## Can I try shrinking a model without training it again?

Yes. Let's start where the first English experiment left off. This uses
the pinned Lab model and the release dataset from the repository. You'll need
Git LFS for their data and model files.

```sh
just fetch_model experiments/usem-lab-potion-2m-embedded-en
just fetch_model datasets/usem-corpus-en
git -C experiments/usem-lab-potion-2m-embedded-en lfs pull
git -C datasets/usem-corpus-en lfs pull

work_dir=$(mktemp -d)
dataset=datasets/usem-corpus-en
reference=experiments/usem-lab-potion-2m-embedded-en/c3-embedded-adapted

just usem_embedded compact --reference "$reference" --out "$work_dir/lab"
just usem_embedded score-compact \
  --reference "$reference" --lab "$work_dir/lab" --dataset "$dataset" \
  --split validation --out "$work_dir/validation.json"
```

`compact` keeps the vocabulary fixed and tries shorter vectors and
lower-precision weights. It uses scikit-learn to project the original
64-number rows down to 32 or 16 numbers, and NumPy to convert between
32-bit floats, 16-bit floats and 8-bit integers. Each variant has a
`packed.bin` for the firmware and a byte breakdown in `manifest.json`.
The 64-wide variant with one 8-bit integer per weight and a scale per
row takes 1,332,152 bytes, including the tokenizer and scales.
[Read the width and precision experiment][compact].

`score-compact` writes `validation.json` with the comparison against the
reference. It counts correct command matches, wrong actions and how
often a relevant manual passage appears in the first three results
(Hit@3). Each model embeds the queries and passages with its own table.
Look for `d64-int8-row` in the output. On this split, it matched the
32-bit reference with 10 wrong actions and a Hit@3 of about 63%.
The first training experiment uses `score` for the same kind of
comparison. We use validation to choose a candidate and the held-out
test split to check that choice on unseen examples.

## What happens when we change the tokenizer?

`vocab-sizes` tries 4,000, 8,000 and 16,000 entries at the same width.
It rebuilds the tokenizer and lines up the rows with the new IDs.
`score-vocab-sizes` checks the same quality measures and reports which
words now break into more pieces. A word can still be recognized and
yet match differently when its vector comes from several smaller
pieces. That's one reason to look at the search scores as well as how
many tokens the model recognizes. [Read the vocabulary
experiment][vocabulary].

## How do we add a language?

Take the English dataset and one question: how would an Italian speaker say
the same thing? `language-work` lists every text that needs a translation, and
`language-translate` asks a machine translator for it, a batch at a time. The
output file grows line by line, so a run that stops after forty minutes starts
again where it stopped. `language-check` then looks for translations that
dropped an identifier such as `spi_slave_init`, stopped at the token limit, left
the text in English or, for Chinese, used one of 36 Traditional characters. It
does not see a passage that lost a sentence and still ends normally.

`language-build` joins the translations with the human commands of MASSIVE and
writes a dataset with the same record ids and splits as the English one. If
two commands became equal after translation, the one in training goes. Then
`language-review` writes the test split as a table for a reviewer.

`edition-train` builds the model. It keeps the pieces of a multilingual
tokenizer, starts each row from Potion multilingual, and fits the rows so that a
translated text gets the vector that the English release gives the English
original. It scores the grid on validation and exports one winner per size.
`edition-score` compares those two models on the requested split with the English
release on the same record ids, and with Potion multilingual cut to 64 values.
[Read the language editions experiment][languages].

## How do we build one model for all six languages?

`multilingual-data` joins the six language datasets into one. It checks that
translations with the same record ID share a split. Within each passage, query
or command table, it checks for normalized text shared between training and a
held-out split in different languages. A match blocks the build for passages
and queries, or drops the training record for commands. These checks cover
the combined records. The initial weights can carry earlier training exposure,
and text can recur across tables. `multilingual-train` takes the union of the
six edition vocabularies at each size, starts each row from the mean of the
edition rows weighted by how often the training text uses it, and aligns the
rows with the vectors of µSEM-1M-en. It scores a grid on validation and exports
the winner.
`multilingual-score` compares that model, per language, with its dedicated
edition and with Potion multilingual cut to 64 values, and scores all 30
directions of query language and passage language. [Read the multilingual
experiment][multilingual].

## Where does esp-agent come in?

For the vocabulary experiment, esp-agent's Rust packer produces the
firmware-ready images. The Python `vocab-manifest` command reads those
images back and checks that their decoded rows exactly match the ones
we scored. The Rust tests also compare token IDs and vectors against
the Python fixtures. Those checks catch mistakes that an overall
search score can hide.

How fast does that image search on a real chip? For that we switch to
esp-agent's benchmark recipes. They build the firmware, run it on the
ESP32-S3 and measure the full firmware size, RAM use and response times.
The Python size breakdown tells me how much space the packed model
takes. The board measurements tell me what it costs to use it.
[esp-agent][esp-agent] · [ESP32-S3 benchmark commands and results][board]

[english]: experiments/2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
[compact]: experiments/2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md
[vocabulary]: experiments/2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md
[languages]: experiments/2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md
[multilingual]: experiments/2026-12-14-build-one-multilingual-esp-embedding-model-for-six-languages.md
[board]: experiments/2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md
[python-source]: https://github.com/veeso/usem/tree/main/tools/usem_embedded
[esp-agent]: https://github.com/veeso/esp-agent
[model2vec]: https://github.com/MinishLab/model2vec
[bge]: https://huggingface.co/BAAI/bge-base-en-v1.5
[sentence-transformers]: https://github.com/UKPLab/sentence-transformers
