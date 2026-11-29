#!/usr/bin/env python
"""Local TCP policy server for manual FANUC chunk execution."""

from __future__ import annotations

import argparse
import pickle
import socket
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fanuc_policy_runtime import FanucPolicyRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve FANUC policy inference over localhost TCP.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "runs/fanuc_haptic/checkpoints/ckpt_step_0002000.pt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "src/policies/config/fanuc_haptic_1s.json",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9555)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = conn.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(conn: socket.socket) -> object:
    header = recv_exact(conn, 8)
    (size,) = struct.unpack("<Q", header)
    return pickle.loads(recv_exact(conn, int(size)))


def send_msg(conn: socket.socket, payload: object) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("<Q", len(data)) + data)


def main() -> None:
    args = parse_args()
    runtime = FanucPolicyRuntime(checkpoint=args.checkpoint, config=args.config, device=args.device)
    print(f"[policy-server] loaded {args.checkpoint}")
    print(f"[policy-server] listening on {args.host}:{args.port}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        while True:
            conn, addr = server.accept()
            print(f"[policy-server] client connected: {addr[0]}:{addr[1]}")
            with conn:
                while True:
                    try:
                        request = recv_msg(conn)
                    except ConnectionError:
                        break
                    if not isinstance(request, dict):
                        send_msg(conn, {"ok": False, "error": "request must be a dict"})
                        continue
                    if request.get("type") == "quit":
                        send_msg(conn, {"ok": True})
                        return
                    if request.get("type") == "info":
                        send_msg(conn, {
                            "ok": True,
                            "action_dim": int(getattr(runtime, "action_dim", 0)),
                            "n_obs_steps": int(getattr(runtime, "n_obs_steps", 1)),
                            "n_image_obs_steps": int(getattr(runtime, "n_image_obs_steps", 1)),
                            "history_padding": runtime.history_padding,
                            "uses_force": bool(getattr(runtime, "uses_force", False)),
                        })
                        continue
                    if request.get("type") != "predict":
                        send_msg(conn, {"ok": False, "error": f"unknown request type {request.get('type')!r}"})
                        continue
                    try:
                        # Sequence keys (oldest -> newest) support n_obs_steps > 1;
                        # fall back to the legacy single-observation keys.
                        result = runtime.predict(
                            external_bgr=request.get("external_bgr_seq", request["external_bgr"]),
                            wrist_bgr=request.get("wrist_bgr_seq", request["wrist_bgr"]),
                            state=request.get("state_seq", request["state"]),
                            force_window=request.get("force_window"),
                        )
                        send_msg(conn, {"ok": True, **result})
                    except Exception as error:
                        send_msg(conn, {"ok": False, "error": repr(error)})
            print("[policy-server] client disconnected")


if __name__ == "__main__":
    main()
