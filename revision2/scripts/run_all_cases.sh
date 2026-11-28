#!/bin/bash
# Compatibility wrapper; use run_cases.py directly on Windows.
set -eu
REPO=$1; AMOS=$2; OUT=$3; shift 3
if [ "$#" -gt 0 ]; then
  exec python3 -I "$(dirname "$0")/run_cases.py" --repo "$REPO" --amos "$AMOS" --out "$OUT" --cases "$@"
fi
exec python3 -I "$(dirname "$0")/run_cases.py" --repo "$REPO" --amos "$AMOS" --out "$OUT"
