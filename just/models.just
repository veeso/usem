# Check out one model or dataset submodule at its recorded revision, e.g. datasets/usem-corpus-en.
[group('models')]
fetch_model directory:
  git submodule update --init -- {{ quote(directory) }}

# Run the embedded experiment tooling, e.g. `just usem_embedded --help`.
[group('models')]
usem_embedded *args:
  uv run --locked usem-embedded {{ args }}
