# Run a tool from the locked development group, without the training dependencies.
uv_dev := "uv run --locked --only-group dev"

# Install every dependency from the lockfile.
[group('setup')]
setup:
  uv sync --locked

# Format Markdown, Python, TOML, and YAML files.
[group('code-check')]
fmt args="":
  dprint fmt {{ args }}

# Check formatting without changing files.
[group('code-check')]
fmt_check args="":
  dprint check {{ args }}

# Lint the Python code.
[group('code-check')]
lint args="":
  {{ uv_dev }} ruff check {{ args }}

# Apply the safe lint fixes.
[group('code-check')]
lint_fix: (lint "--fix")

# Type check the Python code.
[group('code-check')]
typecheck args="":
  uv run --locked ty check {{ args }}

# Run the tests; extra arguments go to pytest.
[group('code-check')]
test *args:
  uv run --locked pytest {{ args }}

# Scan paths for verified or unknown secrets.
[group('code-check')]
scan_secrets *args=".":
  trufflehog filesystem {{ args }} --results=verified,unknown --fail --fail-on-scan-errors --no-update

# Audit the GitHub Actions workflows.
[group('code-check')]
audit_workflows:
  zizmor .github/workflows

# Run the complete local quality gate.
[group('code-check')]
check: fmt_check lint typecheck test
