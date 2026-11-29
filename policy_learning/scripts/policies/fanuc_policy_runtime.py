#!/usr/bin/env python
"""Small runtime wrapper for FANUC haptic policy inference.

Supports n_obs_steps >= 1: ``predict`` accepts either a single observation or
a sequence (oldest -> newest) per input. The last ``n_obs_steps`` entries are
used; missing entries follow the padding mode stored in the checkpoint.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from policies.algorithms.flow_matching import FlowMatchingAlgorithm
from policies.config import load_run_config
from policies.training.input_adapters import ImageInputAdapter
from policies.training.policy_loading import load_robot_flow_policy
from policies.training.trainer import move_to_device


def crop_resize(
    frame_bgr: np.ndarray,
    image_size: int,
    crop_xywh: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if crop_xywh is None:
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop_xywh = (x0, y0, side, side)
    x0, y0, crop_w, crop_h = (int(value) for value in crop_xywh)
    if crop_w <= 0 or crop_h <= 0 or crop_w != crop_h:
        raise ValueError(f"crop_xywh must define a positive square crop, got {crop_xywh}")
    if x0 < 0 or y0 < 0 or x0 + crop_w > w or y0 + crop_h > h:
        raise ValueError(
            f"crop_xywh={crop_xywh} is outside source frame width={w}, height={h}"
        )
    cropped = frame_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)


def center_crop_resize(frame_bgr: np.ndarray, image_size: int) -> np.ndarray:
    """Backward-compatible centered square preprocessing."""
    return crop_resize(frame_bgr, image_size)


def _as_seq(x: Any) -> list:
    """Normalize a single item / list / tuple into a list (oldest -> newest)."""
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


class FanucPolicyRuntime:
    def __init__(
        self,
        *,
        checkpoint: Path | str,
        config: Path | str = REPO_ROOT / "src/policies/config/fanuc_haptic_1s.json",
        device: str | None = None,
    ) -> None:
        self.config_path = Path(config)
        self.checkpoint = Path(checkpoint)
        cfg = load_run_config(self.config_path)
        self.cfg = cfg
        self.device = torch.device(device or (cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu")))
        self.policy = load_robot_flow_policy(self.checkpoint, device=self.device)
        self.history_padding = self.policy.feature_config.history_padding
        self.policy.model.eval()
        self.flow_algo = FlowMatchingAlgorithm(config=cfg.algo)
        self.adapter = ImageInputAdapter(
            feature_config=self.policy.feature_config,
            cameras=tuple(self.policy.cameras),
        )
        self.image_size = int(cfg.model.raw_image_size)
        configured_external_crop = getattr(cfg.model, "external_crop_xywh", None)
        self.external_crop_xywh = (
            None
            if configured_external_crop is None
            else tuple(int(value) for value in configured_external_crop)
        )
        self.n_state_obs_steps = int(getattr(self.policy.model, "n_obs_steps", 1))
        self.n_image_obs_steps = int(
            getattr(self.policy.model, "n_image_obs_steps", self.n_state_obs_steps)
        )
        # Backwards-compatible public attribute used by existing integrations.
        self.n_obs_steps = self.n_state_obs_steps
        self.uses_force = bool(getattr(cfg.model, "use_force", False))
        # Advertised to clients via the server's "info" request so deployment
        # can adapt to the checkpoint (e.g. detect a trailing gripper action dim).
        self.action_dim = int(getattr(self.policy.model, "action_dim", 0))

    def _stack_history(self, items: list, steps: int) -> list:
        """Take the last steps, applying the checkpoint's startup padding."""
        if not items:
            raise ValueError("Observation history must contain at least one item")
        H = int(steps)
        items = items[-H:]
        if len(items) < H:
            padding = items[-1] if self.history_padding == "current" else items[0]
            items = [padding] * (H - len(items)) + items
        return items

    @torch.no_grad()
    def predict(
        self,
        *,
        external_bgr: np.ndarray | Sequence[np.ndarray],
        wrist_bgr: np.ndarray | Sequence[np.ndarray],
        state: np.ndarray | Sequence[np.ndarray],
        force_window: np.ndarray | None = None,
    ) -> dict[str, Any]:
        ext_seq = self._stack_history(_as_seq(external_bgr), self.n_image_obs_steps)
        wri_seq = self._stack_history(_as_seq(wrist_bgr), self.n_image_obs_steps)
        state_arr = np.asarray(state, dtype=np.float32)
        state_seq = self._stack_history(
            list(state_arr) if state_arr.ndim == 2 else [state_arr], self.n_state_obs_steps
        )

        images = {
            "external": np.stack(
                [
                    crop_resize(f, self.image_size, self.external_crop_xywh)
                    for f in ext_seq
                ]
            ),
            "wrist": np.stack([center_crop_resize(f, self.image_size) for f in wri_seq]),
        }  # (H, S, S, 3) each
        image_payload = {
            cam: torch.from_numpy(images[cam][None, ...]).permute(0, 1, 4, 2, 3).to(torch.uint8)
            for cam in self.policy.cameras
        }  # (1, H, 3, S, S)
        raw_batch = {
            "state": torch.from_numpy(np.stack(state_seq)[None, ...]).float(),  # (1, H, 9)
            "images": image_payload,
            "task_indices": torch.zeros((1, 2), dtype=torch.long),
        }
        if force_window is not None and self.uses_force:
            fw = np.asarray(force_window, dtype=np.float32)
            if fw.ndim == 2:
                # A single force window should be shared across the same
                # observation history length used for images/state.
                fw = np.repeat(fw[None, ...], self.n_obs_steps, axis=0)  # (H, W, 6)
            elif fw.ndim == 3:
                fw = np.stack(self._stack_history(list(fw), self.n_obs_steps), axis=0)  # (H, W, 6)
            else:
                raise ValueError(f"Expected force_window with ndim 2 or 3, got shape {tuple(fw.shape)}")
            raw_batch["force"] = torch.from_numpy(fw[None, ...]).float()  # (1, H, W, 6)
        batch = self.policy.processor(move_to_device(raw_batch, self.device))
        infer_kwargs = self.adapter.pack_infer(batch)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        pred_norm = self.policy.model.generate_actions(
            flow_algo=self.flow_algo,
            batch_size=1,
            **infer_kwargs,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        actions = self.policy.denormalize_actions(pred_norm).detach().cpu().numpy()[0].astype(np.float32)
        return {
            "actions": actions,
            "latency_ms": latency_ms,
            "checkpoint": str(self.checkpoint),
            "device": str(self.device),
            "n_obs_steps": self.n_obs_steps,
            "n_state_obs_steps": self.n_state_obs_steps,
            "n_image_obs_steps": self.n_image_obs_steps,
        }
