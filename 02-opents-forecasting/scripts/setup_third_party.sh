#!/usr/bin/env bash
# Fetch the official DUET / OpenTS benchmark code at the pinned commit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=dcc6e6780a9138731b64b9b5398a94a1d97033f0
SRC="${DUET_SOURCE:-https://github.com/decisionintelligence/DUET.git}"
mkdir -p "$ROOT/third_party"
if [ ! -d "$ROOT/third_party/DUET/.git" ]; then
  git clone "$SRC" "$ROOT/third_party/DUET"
fi
git -C "$ROOT/third_party/DUET" checkout --quiet "$COMMIT"
echo "DUET at $(git -C "$ROOT/third_party/DUET" rev-parse HEAD)"
