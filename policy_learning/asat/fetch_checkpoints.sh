#!/usr/bin/env bash
# Download the released baseline checkpoints into asat/checkpoints/haptic_with_shade/ and verify their sha256.
#   bash asat/fetch_checkpoints.sh [rep ...]          # default: all reps
#   bash asat/fetch_checkpoints.sh --gh [rep ...]     # from the GitHub release instead (needs gh auth + repo access)
# Default source: the public Hugging Face dataset repo DiscreteRTC/dRTC, folder fanuc/checkpoints/haptic_with_shade/
# (no login needed; uses huggingface_hub from the python on PATH or $ROBO_PY).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$HERE/checkpoints/haptic_with_shade
mkdir -p "$OUT"
if [ "${1:-}" = "--gh" ]; then
  shift
  TAG=${ASAT_RELEASE_TAG:-asat-haptic_with_shade-seed0}
  REPO=${ASAT_RELEASE_REPO:-GuanhuaJi/haptic-policy-learning}
  PAT=(--pattern SHA256SUMS.txt)
  if [ $# -eq 0 ]; then PAT+=(--pattern '*'); else for r in "$@"; do PAT+=(--pattern "${r}_seed*"); done; fi
  gh release download "$TAG" --repo "$REPO" --dir "$OUT" --skip-existing "${PAT[@]}"
else
  "${ROBO_PY:-python}" - "$OUT" "$@" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_files
out, reps = Path(sys.argv[1]), sys.argv[2:]
repo, sub = "DiscreteRTC/dRTC", "fanuc/checkpoints/haptic_with_shade/"
files = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith(sub)]
want = [f for f in files if f.endswith("SHA256SUMS.txt") or not reps
        or any(Path(f).name.startswith(f"{r}_seed") for r in reps)]
for f in want:
    dst = out / Path(f).name
    if dst.exists():
        continue
    shutil.copy(hf_hub_download(repo, f, repo_type="dataset"), dst)
    print("downloaded", dst.name, flush=True)
PY
fi
(cd "$OUT" && grep -F -f <(ls) SHA256SUMS.txt | sha256sum -c -)
ls "$OUT"
