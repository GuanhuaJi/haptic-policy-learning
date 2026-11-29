#!/usr/bin/env python3
"""Episode recorder for RealSense color data."""
from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyrealsense2 as rs


EXTERNAL_COLOR_WIDTH = 640
EXTERNAL_COLOR_HEIGHT = 480
EXTERNAL_COLOR_FPS = 30

WRIST_COLOR_WIDTH = 640
WRIST_COLOR_HEIGHT = 480
WRIST_COLOR_FPS = 30

D435_MODEL_TOKEN = "D435"
D405_MODEL_TOKEN = "D405"


@dataclass
class CameraSpec:
    label: str
    model_token: str
    serial: str
    name: str


@dataclass
class CameraRuntime:
    spec: CameraSpec
    pipeline: rs.pipeline
    color_width: int
    color_height: int
    color_fps: int
    writer: Optional[cv2.VideoWriter] = None
    timestamp_file: Optional[object] = None
    timestamp_writer: Optional[csv.writer] = None
    frame_index: int = 0
    latest_image: Optional[np.ndarray] = None
    latest_rs_timestamp_ms: float = 0.0
    last_frame_perf: float = 0.0


class RealSenseEpisodeRecorder:
    """Record one or two RealSense color streams into timestamped episodes."""

    def __init__(
        self,
        dataset_root: Path | str,
        external_serial: str | None = None,
        wrist_serial: str | None = None,
        enable_wrist: bool = True,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.external = self._open_camera("external", D435_MODEL_TOKEN, external_serial)
        self.wrist = (
            self._open_camera("wrist", D405_MODEL_TOKEN, wrist_serial)
            if enable_wrist
            else None
        )
        self.recording = False
        self.episode_dir: Optional[Path] = None
        self.events_file: Optional[object] = None
        self.events_writer: Optional[csv.writer] = None
        self.metadata: dict = {}
        self._lock = threading.RLock()
        # Separate lock held only during the (slow) video encode/write and while
        # releasing the writers, so a frame write never blocks the UI-facing
        # state lock (self._lock) used by preview()/latest_images().
        self._write_lock = threading.Lock()
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None

    def _active_cameras(self) -> list[CameraRuntime]:
        cameras = [self.external]
        if self.wrist is not None:
            cameras.append(self.wrist)
        return cameras

    def enabled_camera_labels(self) -> tuple[str, ...]:
        return tuple(camera.spec.label for camera in self._active_cameras())

    @staticmethod
    def list_devices() -> list[dict[str, str]]:
        context = rs.context()
        devices = []
        for device in context.query_devices():
            devices.append(
                {
                    "name": device.get_info(rs.camera_info.name),
                    "serial": device.get_info(rs.camera_info.serial_number),
                    "firmware": (
                        device.get_info(rs.camera_info.firmware_version)
                        if device.supports(rs.camera_info.firmware_version)
                        else ""
                    ),
                    "usb_type": (
                        device.get_info(rs.camera_info.usb_type_descriptor)
                        if device.supports(rs.camera_info.usb_type_descriptor)
                        else ""
                    ),
                }
            )
        return devices

    def _find_device(self, model_token: str, serial_override: str | None) -> CameraSpec:
        devices = self.list_devices()
        if serial_override:
            for device in devices:
                if device["serial"] == serial_override:
                    return CameraSpec("", model_token, device["serial"], device["name"])
            raise RuntimeError(f"Could not find RealSense serial {serial_override}")

        for device in devices:
            if model_token.lower() in device["name"].lower():
                return CameraSpec("", model_token, device["serial"], device["name"])

        available = ", ".join(
            f"{device['name']} serial={device['serial']}" for device in devices
        )
        if not available:
            available = "none"
        raise RuntimeError(
            f"Could not find RealSense camera containing '{model_token}'. "
            f"Available devices: {available}"
        )

    def _open_camera(
        self,
        label: str,
        model_token: str,
        serial_override: str | None,
    ) -> CameraRuntime:
        spec = self._find_device(model_token, serial_override)
        spec.label = label

        if model_token == D435_MODEL_TOKEN:
            color_width = EXTERNAL_COLOR_WIDTH
            color_height = EXTERNAL_COLOR_HEIGHT
            color_fps = EXTERNAL_COLOR_FPS
        else:
            color_width = WRIST_COLOR_WIDTH
            color_height = WRIST_COLOR_HEIGHT
            color_fps = WRIST_COLOR_FPS

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(spec.serial)
        config.enable_stream(
            rs.stream.color,
            color_width,
            color_height,
            rs.format.bgr8,
            color_fps,
        )
        pipeline.start(config)
        return CameraRuntime(
            spec=spec,
            pipeline=pipeline,
            color_width=color_width,
            color_height=color_height,
            color_fps=color_fps,
        )

    def start(
        self,
        episode_dir: Path | str | None = None,
        episode_id: str | None = None,
        command_start_wall_ns: int | None = None,
        command_start_perf_ns: int | None = None,
    ) -> Path:
        with self._lock:
            if self.recording:
                assert self.episode_dir is not None
                return self.episode_dir

            if episode_dir is None:
                self.dataset_root.mkdir(parents=True, exist_ok=True)
                episode_id = episode_id or f"episode_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                self.episode_dir = self.dataset_root / episode_id
            else:
                self.episode_dir = Path(episode_dir)
                episode_id = episode_id or self.episode_dir.name
            self.episode_dir.mkdir(parents=True, exist_ok=True)

            start_wall_ns = time.time_ns()
            start_perf_ns = time.perf_counter_ns()
            wall_start = datetime.now().isoformat(timespec="milliseconds")

            self.events_file = (self.episode_dir / "events.csv").open(
                "w", newline="", encoding="utf-8"
            )
            self.events_writer = csv.writer(self.events_file)
            self.events_writer.writerow(["t_event_wall_ns", "t_event_perf_ns", "event"])
            self.events_writer.writerow([start_wall_ns, start_perf_ns, "start"])
            self.events_file.flush()

            for camera in self._active_cameras():
                self._start_camera_writer(camera)

            cameras_metadata = {
                self.external.spec.label: {
                    "model_token": self.external.spec.model_token,
                    "name": self.external.spec.name,
                    "serial": self.external.spec.serial,
                    "video": "external.mp4",
                    "timestamps": "external_frames.csv",
                    "color_width": self.external.color_width,
                    "color_height": self.external.color_height,
                    "color_fps": self.external.color_fps,
                },
            }
            if self.wrist is not None:
                cameras_metadata[self.wrist.spec.label] = {
                    "model_token": self.wrist.spec.model_token,
                    "name": self.wrist.spec.name,
                    "serial": self.wrist.spec.serial,
                    "video": "wrist.mp4",
                    "timestamps": "wrist_frames.csv",
                    "color_width": self.wrist.color_width,
                    "color_height": self.wrist.color_height,
                    "color_fps": self.wrist.color_fps,
                }

            self.metadata = {
                "episode_id": episode_id,
                "episode_dir": str(self.episode_dir),
                "wall_start": wall_start,
                "t_start_wall_ns": start_wall_ns,
                "t_start_perf_ns": start_perf_ns,
                "t_command_start_wall_ns": command_start_wall_ns,
                "t_command_start_perf_ns": command_start_perf_ns,
                "color_width": self.external.color_width,
                "color_height": self.external.color_height,
                "color_fps": self.external.color_fps,
                "cameras": cameras_metadata,
            }

            # Seed the liveness clock so the stall watchdog does not fire on the
            # first poll before any frame has been written for this episode.
            seed = time.perf_counter()
            for camera in self._active_cameras():
                camera.last_frame_perf = seed

            self.recording = True
            print(f"[recorder] started {self.episode_dir}")
            return self.episode_dir

    def _start_camera_writer(self, camera: CameraRuntime) -> None:
        assert self.episode_dir is not None
        video_path = self.episode_dir / f"{camera.spec.label}.mp4"
        timestamp_path = self.episode_dir / f"{camera.spec.label}_frames.csv"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        camera.writer = cv2.VideoWriter(
            str(video_path),
            fourcc,
            camera.color_fps,
            (camera.color_width, camera.color_height),
        )
        if not camera.writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {video_path}")

        camera.timestamp_file = timestamp_path.open("w", newline="", encoding="utf-8")
        camera.timestamp_writer = csv.writer(camera.timestamp_file)
        camera.timestamp_writer.writerow(
            ["frame_index", "t_capture_wall_ns", "t_capture_perf_ns", "rs_timestamp_ms"]
        )
        camera.frame_index = 0

    def stop(self) -> None:
        with self._lock:
            if not self.recording:
                return

            assert self.episode_dir is not None
            stop_wall_ns = time.time_ns()
            stop_perf_ns = time.perf_counter_ns()
            wall_stop = datetime.now().isoformat(timespec="milliseconds")

            if self.events_writer is not None:
                self.events_writer.writerow([stop_wall_ns, stop_perf_ns, "end"])
            if self.events_file is not None:
                self.events_file.flush()
                self.events_file.close()
                self.events_file = None
                self.events_writer = None

            # Stop writing frames first (wait for any in-progress write), then
            # finalize the mp4/timestamp files. self.recording is still True here,
            # but the write lock blocks a concurrent poll from writing mid-release.
            self.recording = False
            with self._write_lock:
                for camera in self._active_cameras():
                    self._stop_camera_writer(camera)

            self.metadata["wall_stop"] = wall_stop
            self.metadata["t_stop_wall_ns"] = stop_wall_ns
            self.metadata["t_stop_perf_ns"] = stop_perf_ns
            self.metadata["duration_wall_ns"] = stop_wall_ns - int(
                self.metadata["t_start_wall_ns"]
            )
            self.metadata["duration_perf_ns"] = stop_perf_ns - int(
                self.metadata["t_start_perf_ns"]
            )
            self.metadata["frame_counts"] = {
                camera.spec.label: camera.frame_index
                for camera in self._active_cameras()
            }
            with (self.episode_dir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2)

            print(f"[recorder] stopped {self.episode_dir}")
            self.recording = False
            self.episode_dir = None

    @staticmethod
    def _stop_camera_writer(camera: CameraRuntime) -> None:
        if camera.writer is not None:
            camera.writer.release()
            camera.writer = None
        if camera.timestamp_file is not None:
            camera.timestamp_file.flush()
            camera.timestamp_file.close()
            camera.timestamp_file = None
            camera.timestamp_writer = None

    def poll_cameras(self) -> None:
        for camera in self._active_cameras():
            # Grab + decode the frame under the short state lock (updates
            # latest_image for the preview); do the slow video write outside it.
            with self._lock:
                frame = self._poll_color(camera)
                recording = self.recording
            if frame is None or not recording:
                continue
            image, t_capture_wall_ns, t_capture_perf_ns, rs_timestamp_ms = frame
            with self._write_lock:
                self._write_frame(
                    camera,
                    image,
                    t_capture_wall_ns,
                    t_capture_perf_ns,
                    rs_timestamp_ms,
                )

    def start_background_polling(self) -> None:
        if self._poll_thread is not None and self._poll_thread.is_alive():
            return
        self._poll_stop.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, name="realsense-poll", daemon=True)
        self._poll_thread.start()

    def stop_background_polling(self) -> None:
        self._poll_stop.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=2.0)
            self._poll_thread = None

    def _poll_loop(self) -> None:
        while not self._poll_stop.is_set():
            self.poll_cameras()
            time.sleep(0.001)

    @staticmethod
    def _poll_color(
        camera: CameraRuntime,
    ) -> Optional[tuple[np.ndarray, int, int, float]]:
        # A camera that has died / dropped off USB makes the pipeline raise here
        # ("...cannot be called before start()"). Treat that as "no frame" so the
        # stall watchdog can act instead of crashing the whole recorder.
        try:
            ok, frames = camera.pipeline.try_wait_for_frames(1)
        except RuntimeError:
            return None
        if not ok:
            return None

        color_frame = frames.get_color_frame()
        if not color_frame:
            return None

        t_capture_wall_ns = time.time_ns()
        t_capture_perf_ns = time.perf_counter_ns()
        rs_timestamp_ms = float(color_frame.get_timestamp())
        # Copy out of the librealsense frame buffer so we don't keep the frame
        # alive (starving the pool) or read torn data after it is recycled.
        image = np.array(color_frame.get_data(), copy=True)
        camera.latest_image = image
        camera.latest_rs_timestamp_ms = rs_timestamp_ms
        camera.last_frame_perf = time.perf_counter()

        return image, t_capture_wall_ns, t_capture_perf_ns, rs_timestamp_ms

    @staticmethod
    def _write_frame(
        camera: CameraRuntime,
        image: np.ndarray,
        t_capture_wall_ns: int,
        t_capture_perf_ns: int,
        rs_timestamp_ms: float,
    ) -> None:
        if camera.writer is None or camera.timestamp_writer is None:
            return
        camera.writer.write(image)
        camera.timestamp_writer.writerow(
            [
                camera.frame_index,
                t_capture_wall_ns,
                t_capture_perf_ns,
                f"{rs_timestamp_ms:.6f}",
            ]
        )
        camera.frame_index += 1

    def preview(self) -> np.ndarray:
        with self._lock:
            previews = [self._preview_image(camera) for camera in self._active_cameras()]
            if len(previews) == 1:
                return previews[0]
            display_height = previews[0].shape[0]
            previews = [
                image
                if image.shape[0] == display_height
                else cv2.resize(
                    image,
                    (
                        round(image.shape[1] * display_height / image.shape[0]),
                        display_height,
                    ),
                    interpolation=cv2.INTER_AREA,
                )
                for image in previews
            ]
            return np.hstack(previews)

    def latest_images(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        with self._lock:
            external = None if self.external.latest_image is None else self.external.latest_image.copy()
            wrist = None
            if self.wrist is not None and self.wrist.latest_image is not None:
                wrist = self.wrist.latest_image.copy()
            return external, wrist

    def latest_frame_indices(self) -> tuple[int, int]:
        with self._lock:
            wrist_index = -1 if self.wrist is None else self.wrist.frame_index
            return self.external.frame_index, wrist_index

    def seconds_since_last_frame(self) -> dict[str, float]:
        """Per-camera seconds since the last received frame, while recording.

        Returns an empty dict when not recording (nothing to watch). Used by the
        live stall watchdog to detect a camera that stopped delivering frames.
        """
        with self._lock:
            if not self.recording:
                return {}
            now = time.perf_counter()
            return {
                camera.spec.label: now - camera.last_frame_perf
                for camera in self._active_cameras()
            }

    @staticmethod
    def _preview_image(camera: CameraRuntime | None) -> np.ndarray:
        if camera is None:
            return np.zeros((WRIST_COLOR_HEIGHT, WRIST_COLOR_WIDTH, 3), dtype=np.uint8)
        if camera.latest_image is None:
            return np.zeros((camera.color_height, camera.color_width, 3), dtype=np.uint8)
        return camera.latest_image.copy()

    def close(self) -> None:
        self.stop_background_polling()
        self.stop()
        # A dead/never-started pipeline raises on stop(); ignore so shutdown and
        # any already-recorded data are not lost to a crash.
        for camera in (self.external, self.wrist):
            if camera is not None:
                try:
                    camera.pipeline.stop()
                except RuntimeError:
                    pass
        cv2.destroyAllWindows()
