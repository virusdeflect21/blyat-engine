#!/usr/bin/env bash
# Kept for existing instructions. tools/assets.py holds the pinned asset list for every platform.
set -euo pipefail
exec python3 "$(dirname -- "${BASH_SOURCE[0]}")/assets.py" "$@"
