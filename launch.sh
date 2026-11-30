#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then
    exec python3 -m lumberchunker serve --open "$@"
fi
exec python -m lumberchunker serve --open "$@"
