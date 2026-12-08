"""Policy server for every baseline: RoboPolicy's scripts/policies/fanuc_policy_server.py main() unchanged (same
socket protocol: info / predict / quit) with FanucPolicyRuntime swapped for asat.policy_runtime.AsatPolicyRuntime.
    python asat/policy_server.py --checkpoint CKPT --config CONFIG [--host 127.0.0.1 --port 9555 --device cuda]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy_runtime import ROOT, AsatPolicyRuntime  # noqa: E402

spec = importlib.util.spec_from_file_location("fanuc_policy_server", ROOT / "scripts/policies/fanuc_policy_server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
server.FanucPolicyRuntime = AsatPolicyRuntime

if __name__ == "__main__":
    server.main()
