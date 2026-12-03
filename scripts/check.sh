#!/usr/bin/env bash
# The full local check set, the same gates CI runs. Used by the pre-push hook:
#   ln -sf ../../scripts/check.sh .git/hooks/pre-push
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p searchcore --quiet
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync python -m search_engine.readme --check
echo "ALL_CHECKS_OK"
