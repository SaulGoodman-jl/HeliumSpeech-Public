#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/2] Verifying headline metrics and privacy/cleanliness constraints ==="
python3 scripts/verify_public_bundle.py

echo ""
echo "=== [2/2] Regenerating publication figures (Figs. 2-8; Fig. 1 if audio present) ==="
python3 scripts/make_electronics_figures.py

echo ""
echo "Done. Regenerated figures are saved in: $ROOT/figures/"
