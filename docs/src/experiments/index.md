# Experiment reports

Every µSEM Lab experiment publishes an IMRaD report here, including the ones
that fail. The results are research evidence, not releases. The models they
produce are listed as experimental models on the [home page](../index.md).

Reports written before 2026-12-13 call the English data `usem-lab-en-splits`. It
is now the release dataset
[µSEM-Corpus-en](https://huggingface.co/datasets/veeso/usem-corpus-en), with the
same data files. To run their commands on the current checkout, replace
`experiments/usem-lab-en-splits` with `datasets/usem-corpus-en`.

Reports are listed oldest first.

- [Train the first ESP-focused embedding model starting from Potion 2M](2026-12-11-train-the-first-esp-focused-embedding-model-starting-from-potion-2m.md),
  2026-12-11. A vocabulary tailored to embedded work packs into 4,340,136 bytes
  instead of 8,015,136 and meets every board limit on the ESP32-S3.
- [Compare narrower and lower-precision variants of the embedded reference model](2026-12-11-compare-narrower-and-lower-precision-variants-of-the-embedded-reference-model.md),
  2026-12-11. At width 64, F16 and INT8 per row keep the reference scores,
  while every 32 and 16 dimension variant loses far more than allowed.
- [Measure low-precision embedding inference on the ESP32-S3](2026-12-11-measure-low-precision-embedding-inference-on-the-esp32-s3.md),
  2026-12-11. INT8 with one scale per row shrinks the firmware image from
  4,562,384 to 1,609,824 bytes and searches faster than F32 on the board.
- [Shrink the embedded vocabulary without losing token-to-row alignment](2026-12-11-shrink-the-embedded-vocabulary-without-losing-token-to-row-alignment.md),
  2026-12-11. On validation, vocabularies of 16,000 and 8,000 entries stay
  within every limit and 4,000 entries do not.
- [Test whether retraining makes a 4,000 entry vocabulary usable](2026-12-12-test-whether-retraining-makes-a-4000-entry-vocabulary-usable.md),
  2026-12-12. Retrained 4,000 × 128 still makes 19 wrong actions on validation
  against 10 for the reference, so the 4,000 entry vocabulary is dropped.
- [Find compact embedding dimensions that retain useful search quality](2026-12-12-find-compact-embedding-dimensions-that-retain-useful-search-quality.md),
  2026-12-12. 8,000 × 64 is the 500K shape and 16,000 × 64 the 1M shape. 16,000 × 32
  fails validation, and 8,000 × 128 retrieves best but misses two board limits.
- [Measure and publish the first ESP-focused Potion derivative](2026-12-12-measure-and-publish-the-first-esp-focused-potion-derivative.md),
  2026-12-12. µSEM-500K-en and µSEM-1M-en are published as `v1`. The 500K
  misses the relative routing floor on test and answers the `off-topic` board
  case, the 1M misses no limit, and both fit the board limits.
- [Add five language variants to each optimized English embedding model](2026-12-13-add-five-language-variants-to-each-optimized-english-embedding-model.md),
  2026-12-13. Italian, French, German, Simplified Chinese and Spanish editions
  at both sizes pass every board limit. Only the Spanish editions meet every
  quality limit, and the other eight miss the English Hit@3 limit or a limit
  against Potion multilingual.
- [Build one multilingual ESP embedding model for six languages](2026-12-14-build-one-multilingual-esp-embedding-model-for-six-languages.md),
  2026-12-14. One model per size serves English, Italian, French, German,
  Simplified Chinese and Spanish and finds passages across them. The 500K
  misses two limits of the frozen rule on test and the 1M misses three, the 1M
  is not better than the 500K across languages, and both pass the board limits
  except the Italian 1M warm search. Both sizes are published.
