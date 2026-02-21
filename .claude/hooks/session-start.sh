#!/bin/bash
# SENTINEL CCTV App — Session Start Hook
# Installs dev tools (linters, type checker, test runner) and app dependencies.
# Dev tools are installed from the local uv offline cache (no network needed).
# App dependencies require PyPI or Artifactory access.

set -euo pipefail

# Only run in remote Claude Code on the web environments
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
VENV_DIR="$PROJECT_DIR/venv"

echo "=== SENTINEL CCTV — Session Setup ==="
echo "Project: $PROJECT_DIR"

# ── 1. Ensure virtual environment exists ──────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv "$VENV_DIR"
fi

# Activate venv and export PYTHONPATH for the session
source "$VENV_DIR/bin/activate"
echo "export PATH=\"$VENV_DIR/bin:\$PATH\"" >> "${CLAUDE_ENV_FILE:-/dev/null}"
echo "export VIRTUAL_ENV=\"$VENV_DIR\"" >> "${CLAUDE_ENV_FILE:-/dev/null}"

# ── 2. Install dev tools from uv offline cache (always works) ─────────────────
echo "Installing dev tools (linter, type checker, test runner)..."
uv pip install --offline \
  ruff \
  flake8 \
  mypy \
  pytest 2>&1 || echo "Warning: some dev tools could not be installed from offline cache"

# ── 3. Install app dependencies ───────────────────────────────────────────────
echo "Installing app dependencies from requirements.txt..."
if uv pip install -r "$PROJECT_DIR/backend/requirements.txt" 2>&1; then
  echo "App dependencies installed successfully."
else
  echo ""
  echo "⚠️  App dependencies could not be installed (network access required)."
  echo "   To install manually, run:"
  echo "   source $VENV_DIR/bin/activate"
  echo "   pip install -r $PROJECT_DIR/backend/requirements.txt"
fi

# ── 4. Create upload/clips directories the app needs ─────────────────────────
mkdir -p /tmp/cctv_uploads /tmp/cctv_clips

echo "=== Session setup complete ==="
