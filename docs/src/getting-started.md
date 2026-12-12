# From text to µSEM

Suppose I want my ESP32 to understand “switch off the kitchen lights.” I can
give the firmware an example like “turn off the lights in the kitchen.” But
how many examples do I need to write before I can ask in my own words?

The same problem comes up when I search a manual. I might type “why does the
motor keep getting too hot?” when the manual calls it “motor overheating.”
In both cases, I'd like to match what the text means even when the words
are different. That's where embeddings come in.

## What is a static embedding?

An embedding is a list of numbers, also called a _vector_. An embedding
model turns a piece of text into one of these lists so we can compare it with
other text. If two sentences mean something similar, we'd like their vectors
to point in roughly the same direction. We can put a number on how closely
they line up using _cosine similarity_.

So how does a sentence become a list of numbers? With a static model like
Potion, the process is fairly simple.

1. A _tokenizer_ breaks the sentence into words or pieces of words, called
   _tokens_. Each token gets a numerical ID.
2. The model uses each ID to find a row in its embedding table. A token
   always gets the same row, whichever sentence it appears in. That's the
   _static_ part.
3. esp-agent averages the rows for the tokens it keeps. This is called
   _mean pooling_. It can also normalize the resulting vector, which gives
   it a length of one while keeping its direction.

For manual search, I can embed the passages ahead of time. When a question
comes in, the firmware embeds it, compares its vector with the stored ones
and returns the closest passages. For commands, I can store example phrases
for each action and let esp-agent propose a match or reject the request.

There's a catch. What happens if I embed “move from A to B” and “move from B
to A”? If they produce the same tokens in a different order, averaging gives
the same result. The application still has to work out the direction. The
same goes for writing an answer to a manual question. That takes a
separate component.

## Why build µSEM if Potion already runs on an ESP32?

The table can stay in flash, the chip's persistent storage. The ESP32 only
has to read the rows it needs and keep a running sum in RAM. That makes a
static model quite practical on a microcontroller. The catch this time is
how much flash the table takes. Potion 2M needs 7.64 MiB with its vocabulary,
and I'd like to use some of that space for firmware, manuals and indexes.

That's what µSEM is for. We're aiming for models with about 250,000, 500,000
and 1 million weights. The goal is to pack each model into under 1 MB
(1.5 MB for µSEM-1M), including the tokenizer, and keep more than 95% of Potion's score on both
command matching and manual search. Those are targets. The
[family specification](specification.md) gives the full release criteria.

## How do we train a smaller model?

For the first English experiment, we started with Potion and looked at which
tokens showed up in device commands and technical manuals. We copied the
rows for tokens we kept. When we added a technical term that Potion used to
split into pieces, we could initialize its row by averaging the old rows
for those pieces.

Then we _fine-tuned_ the table, which means we adjusted its existing numbers
using new examples. A pair could be two ways to ask for the same action, or
a heading from a manual and the passage under it. Training nudges those
pairs closer together and uses the other examples in the batch to teach the
model which texts should be farther apart. We do that work on a computer
and export the finished tokenizer and table for the ESP32.

We also tried _distillation_. We used a larger model as a teacher to supply
starting vectors for a small static model, then fine-tuned that table too.
In this experiment, adapting Potion's rows gave better manual search and
fewer wrong actions than the student. The [first English experiment][english]
shows how each recipe did on the same examples.

## How do we know if a change is an improvement?

There are three ways to make an embedding table smaller. Keep fewer tokens
and you have fewer rows. Shorten each vector and you have fewer numbers per
row. Store each number with fewer bits and the same table takes less space.
That last one is called _quantization_. One version we tested stores
8-bit integers and a scale for each row so the firmware can approximate
the original values.

So, what happens when we try it? With 16,000 tokens and 64 numbers per row,
that 8-bit encoding saved about 3 MB and passed the same board cases as
the original 32-bit version. The packed model still took about 1.33 MB.
[Read the ESP32-S3 experiment][precision].

An 8,000-token candidate packed into 666,244 bytes. It also took one more
wrong action than the reference for that experiment on the held-out test
set. It met the size target and missed the wrong-action limit.
[Read the vocabulary experiment][vocabulary].

We use a validation set to choose candidates and a separate test set to
check how those choices work on unseen commands and manuals. We count
correct command matches and wrong actions, and check how often the right
manual passage appears in the first three results. Then we measure the
packed model, the full firmware image, RAM use and response times on the
ESP32-S3. You'll find the numbers and the steps to reproduce them in the
[experiment reports](experiments/index.md). The first two releases,
µSEM-500K-en and µSEM-1M-en, are on the [release models page](models.md).

Want to see what we actually run? [How we build and test µSEM
models](experiment-tooling.md) walks through the Python tool and a small
experiment you can repeat.

[english]: experiments/2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md
[precision]: experiments/2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md
[vocabulary]: experiments/2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md
