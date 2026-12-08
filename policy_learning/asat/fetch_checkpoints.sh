#!/usr/bin/env bash
# Download the released baseline checkpoints into asat/checkpoints/<group>/ and verify their sha256 (robot PC).
#   bash asat/fetch_checkpoints.sh [rep ...]        # default: all; needs the GitHub CLI (gh auth login)
# Release tag: $ASAT_RELEASE_TAG (default asat-haptic_with_shade-seed0) on $ASAT_RELEASE_REPO.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TAG=${ASAT_RELEASE_TAG:-asat-haptic_with_shade-seed0}
REPO=${ASAT_RELEASE_REPO:-GuanhuaJi/haptic-policy-learning}
OUT=$HERE/checkpoints/haptic_with_shade
mkdir -p "$OUT"
PAT=(--pattern SHA256SUMS.txt)
if [ $# -eq 0 ]; then PAT+=(--pattern '*'); else for r in "$@"; do PAT+=(--pattern "${r}_seed*"); done; fi
gh release download "$TAG" --repo "$REPO" --dir "$OUT" --skip-existing "${PAT[@]}"
(cd "$OUT" && grep -F -f <(ls) SHA256SUMS.txt | sha256sum -c -)
ls "$OUT"
