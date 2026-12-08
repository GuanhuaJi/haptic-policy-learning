#!/usr/bin/env bash
# One-time setup of everything the ASAT baselines need beyond RoboPolicy's own environment (run from anywhere):
#   bash asat/setup_deploy.sh [--no-acodec2]
# 1. asat/.venv-ac2: Python 3.12 env with the vendored official ActionCodec2 (asat/vendor/actioncodec2, native kernels
#    compiled here) -- only the decode / grammar dependencies, no torch. Used by the acodec2 policy's decode worker.
# 2. Checks that RoboPolicy's env (python on PATH, or $ROBO_PY) can import what the other baselines need.
# Needs uv (https://docs.astral.sh/uv/) and a C++ compiler. FAST (asat/vendor/fast), OAT (TorchScript decoder) and the
# representation files (asat/artifacts/) are already in the branch. Checkpoints: asat/fetch_checkpoints.sh.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
if [[ "${1:-}" != "--no-acodec2" ]]; then
  command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
  uv venv -q --python 3.12 --python-preference only-managed "$HERE/.venv-ac2"
  uv pip install -q --python "$HERE/.venv-ac2/bin/python" numpy pyyaml scipy safetensors pybind11 setuptools wheel \
    "transformers>=5.2,<6"
  # --no-deps: the package also lists its VLA-training stack (torch, lerobot, ...), which decoding does not use
  uv pip install -q --python "$HERE/.venv-ac2/bin/python" --no-deps --no-build-isolation "$HERE/vendor/actioncodec2"
  rm -rf "$HERE/vendor/actioncodec2/build" "$HERE/vendor/actioncodec2/src/actioncodec2.egg-info"
  "$HERE/.venv-ac2/bin/python" - "$HERE/artifacts/haptic_with_shade/acodec2_tokenizer" <<'PY'
import sys
from actioncodec2.core.backends.actioncodec2.processor import ActionCodec2Processor
from actioncodec2.core.backends.actioncodec2.native_backend import have_native
p = ActionCodec2Processor.from_pretrained(sys.argv[1])
assert have_native(), "native kernels missing"
print("[setup] ActionCodec2 env ok (native kernels, grammar", int(p.grammar(16).next_token_mask([]).sum()), "first tokens)")
PY
fi
PY=${ROBO_PY:-python}
PYTHONPATH="$PL/src:$HERE${PYTHONPATH:+:$PYTHONPATH}" "$PY" - <<'PY'
import importlib
for m in ("torch", "numpy", "scipy", "h5py", "transformers", "tokenizers", "cv2"):
    importlib.import_module(m)
import torch
torch.jit.load  # OAT decoder
import token_codecs, token_policy, policy_runtime  # noqa: F401
print("[setup] RoboPolicy env ok:", torch.__version__, "cuda", torch.cuda.is_available())
PY
