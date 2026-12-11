"""Pinned revisions, checksums, seeds and policy of the embedded English experiment."""

POTION_REPO = "minishlab/potion-base-2M"
POTION_REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"
POTION_MODEL_SHA256 = "f95ffde02ad06f63ae38eb9d400038cd5ccaf8411ec3cb650c6025113f96cbb8"
POTION_TOKENIZER_SHA256 = (
    "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50"
)

# Shape of the candidate: the µSEM-1M shape of spec.md.
VOCAB_SIZE = 16_000
DIM = 64
MAX_TOKENS = 512

TRAIN_SEED = 42
SPLIT_SALT = "usem-0.8-en-v1"
SAMPLE_SEED = 20261211

# esp-agent's `MatchPolicy::DEFAULT`.
MIN_SIMILARITY = 0.20
MIN_MARGIN = 0.15
MIN_KNOWN_TOKEN_RATIO = 0.5

TEACHER_REPO = "BAAI/bge-base-en-v1.5"
TEACHER_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
