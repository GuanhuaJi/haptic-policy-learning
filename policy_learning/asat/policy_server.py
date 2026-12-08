"""Policy server for every baseline: RoboPolicy's scripts/policies/fanuc_policy_server.py main() unchanged (same
socket protocol: info / predict / quit) with FanucPolicyRuntime swapped for asat.policy_runtime.AsatPolicyRuntime;
a predict request may add "rtc": {"chunk_id", "start", "delay"} (RTC hand-off) and every reply carries "chunk_id".
    python asat/policy_server.py --checkpoint CKPT --config CONFIG [--host 127.0.0.1 --port 9555 --device cuda]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_runtime  # noqa: E402
from policy_runtime import ROOT, AsatPolicyRuntime  # noqa: E402

spec = importlib.util.spec_from_file_location("fanuc_policy_server", ROOT / "scripts/policies/fanuc_policy_server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
server.FanucPolicyRuntime = AsatPolicyRuntime
_recv = server.recv_msg


def _recv_msg(conn):
    """RoboPolicy's recv_msg, also handing a predict request's optional "rtc" field to the runtime."""
    request = _recv(conn)
    if isinstance(request, dict) and request.get("type") == "predict":
        policy_runtime.RTC_REQUEST["rtc"] = request.get("rtc")
    return request


server.recv_msg = _recv_msg

if __name__ == "__main__":
    server.main()
