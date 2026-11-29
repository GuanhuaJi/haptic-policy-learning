from __future__ import annotations

import csv
import json
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyrealsense2 as rs


COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30

WRIST_MODEL_TOKEN = "D405"
EXTERNAL_MODEL_TOKEN = "D435"
HAPTIC_CONTROL_HOST = "127.0.0.1"
HAPTIC_CONTROL_PORT = 9100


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
    writer: Optional[cv2.VideoWriter] = None
    timestamp_file: Optional[object] = None
    timestamp_writer: Optional[csv.writer] = None
    frame_index: int = 0
    latest_image: Optional[np.ndarray] = None
    latest_rs_timestamp_ms: float = 0.0


class EpisodeRecorder:
    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parent
        self.dataset_root = self.root / "dataset"
        self.wrist = self._open_camera("wrist", WRIST_MODEL_TOKEN)
        self.external = self._open_camera("external", EXTERNAL_MODEL_TOKEN)
        self.recording = False
        self.episode_dir: Optional[Path] = None
        self.events_file: Optional[object] = None
        self.events_writer: Optional[csv.writer] = None
        self.metadata: dict = {}
        self.control_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_addr = (HAPTIC_CONTROL_HOST, HAPTIC_CONTROL_PORT)

    def _find_device(self, model_token: str) -> CameraSpec:
        context = rs.context()
        for device in context.query_devices():
            name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            if model_token.lower() in name.lower():
                return CameraSpec(
                    label="",
                    model_token=model_token,
                    serial=serial,
                    name=name,
                )
        raise RuntimeError(f"Could not find RealSense camera containing '{model_token}'")

    def _open_camera(self, label: str, model_token: str) -> CameraRuntime:
        spec = self._find_device(model_token)
        spec.label = label

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(spec.serial)
        config.enable_stream(
            rs.stream.color,
            COLOR_WIDTH,
            COLOR_HEIGHT,
            rs.format.bgr8,
            COLOR_FPS,
        )
        pipeline.start(config)
        return CameraRuntime(spec=spec, pipeline=pipeline)

    def _make_episode_dir(self) -> Path:
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        episode_dir = self.dataset_root / f"episode_{stamp}"
        episode_dir.mkdir()
        return episode_dir

    def start(self) -> None:
        if self.recording:
            return

        self.episode_dir = self._make_episode_dir()
        episode_id = self.episode_dir.name
        start_wall_ns = time.time_ns()
        start_perf_ns = time.perf_counter_ns()
        wall_start = datetime.now().isoformat(timespec="milliseconds")

        self.events_file = (self.episode_dir / "events.csv").open("w", newline="")
        self.events_writer = csv.writer(self.events_file)
        self.events_writer.writerow(["t_event_wall_ns", "t_event_perf_ns", "event"])
        self.events_writer.writerow([start_wall_ns, start_perf_ns, "start"])
        self.events_file.flush()

        for cam in (self.external, self.wrist):
            self._start_camera_writer(cam)

        self.metadata = {
            "episode_id": episode_id,
            "episode_dir": str(self.episode_dir),
            "wall_start": wall_start,
            "t_start_wall_ns": start_wall_ns,
            "t_start_perf_ns": start_perf_ns,
            "color_width": COLOR_WIDTH,
            "color_height": COLOR_HEIGHT,
            "color_fps": COLOR_FPS,
            "haptic_control": {
                "host": HAPTIC_CONTROL_HOST,
                "port": HAPTIC_CONTROL_PORT,
            },
            "cameras": {
                self.external.spec.label: {
                    "model_token": self.external.spec.model_token,
                    "name": self.external.spec.name,
                    "serial": self.external.spec.serial,
                    "video": "external.mp4",
                    "timestamps": "external_frames.csv",
                },
                self.wrist.spec.label: {
                    "model_token": self.wrist.spec.model_token,
                    "name": self.wrist.spec.name,
                    "serial": self.wrist.spec.serial,
                    "video": "wrist.mp4",
                    "timestamps": "wrist_frames.csv",
                },
            },
        }

        self._send_control(f"START|{episode_id}|{self.episode_dir}|{start_wall_ns}\n")
        self.recording = True
        print(f"Recording started: {self.episode_dir}")

    def _start_camera_writer(self, cam: CameraRuntime) -> None:
        assert self.episode_dir is not None
        video_path = self.episode_dir / f"{cam.spec.label}.mp4"
        timestamp_path = self.episode_dir / f"{cam.spec.label}_frames.csv"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cam.writer = cv2.VideoWriter(
            str(video_path),
            fourcc,
            COLOR_FPS,
            (COLOR_WIDTH, COLOR_HEIGHT),
        )
        cam.timestamp_file = timestamp_path.open("w", newline="")
        cam.timestamp_writer = csv.writer(cam.timestamp_file)
        cam.timestamp_writer.writerow(
            ["frame_index", "t_capture_wall_ns", "t_capture_perf_ns", "rs_timestamp_ms"]
        )
        cam.frame_index = 0

    def stop(self) -> None:
        if not self.recording:
            return

        assert self.episode_dir is not None
        episode_id = self.episode_dir.name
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

        for cam in (self.external, self.wrist):
            self._stop_camera_writer(cam)

        self.metadata["wall_stop"] = wall_stop
        self.metadata["t_stop_wall_ns"] = stop_wall_ns
        self.metadata["t_stop_perf_ns"] = stop_perf_ns
        self.metadata["duration_wall_ns"] = stop_wall_ns - int(self.metadata["t_start_wall_ns"])
        self.metadata["duration_perf_ns"] = stop_perf_ns - int(self.metadata["t_start_perf_ns"])
        with (self.episode_dir / "metadata.json").open("w") as f:
            json.dump(self.metadata, f, indent=2)

        self._send_control(f"STOP|{episode_id}|{stop_wall_ns}\n")
        print(f"Recording stopped: {self.episode_dir}")
        self.recording = False
        self.episode_dir = None

    def _stop_camera_writer(self, cam: CameraRuntime) -> None:
        if cam.writer is not None:
            cam.writer.release()
            cam.writer = None
        if cam.timestamp_file is not None:
            cam.timestamp_file.flush()
            cam.timestamp_file.close()
            cam.timestamp_file = None
            cam.timestamp_writer = None

    def close(self) -> None:
        self.stop()
        self.control_socket.close()
        self.wrist.pipeline.stop()
        self.external.pipeline.stop()
        cv2.destroyAllWindows()

    def _poll_color(self, cam: CameraRuntime) -> Optional[tuple[np.ndarray, int, int, float]]:
        ok, frames = cam.pipeline.try_wait_for_frames(1)
        if not ok:
            return None
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        t_capture_wall_ns = time.time_ns()
        t_capture_perf_ns = time.perf_counter_ns()
        rs_timestamp_ms = float(color_frame.get_timestamp())
        image = np.asanyarray(color_frame.get_data())
        cam.latest_image = image
        cam.latest_rs_timestamp_ms = rs_timestamp_ms
        return image, t_capture_wall_ns, t_capture_perf_ns, rs_timestamp_ms

    def _write_frame(
        self,
        cam: CameraRuntime,
        image: np.ndarray,
        t_capture_wall_ns: int,
        t_capture_perf_ns: int,
        rs_timestamp_ms: float,
    ) -> None:
        if cam.writer is None or cam.timestamp_writer is None:
            return
        cam.writer.write(image)
        cam.timestamp_writer.writerow(
            [cam.frame_index, t_capture_wall_ns, t_capture_perf_ns, f"{rs_timestamp_ms:.6f}"]
        )
        cam.frame_index += 1

    def _send_control(self, message: str) -> None:
        self.control_socket.sendto(message.encode("utf-8"), self.control_addr)

    def run(self) -> None:
        print("Controls: s=start, e=end, q=quit")
        print(f"wrist:    {self.wrist.spec.name} serial={self.wrist.spec.serial}")
        print(f"external: {self.external.spec.name} serial={self.external.spec.serial}")

        while True:
            external_frame = self._poll_color(self.external)
            wrist_frame = self._poll_color(self.wrist)

            if self.recording:
                if external_frame is not None:
                    external_image, external_wall_ns, external_perf_ns, external_rs_ts = external_frame
                    self._write_frame(
                        self.external,
                        external_image,
                        external_wall_ns,
                        external_perf_ns,
                        external_rs_ts,
                    )
                if wrist_frame is not None:
                    wrist_image, wrist_wall_ns, wrist_perf_ns, wrist_rs_ts = wrist_frame
                    self._write_frame(
                        self.wrist,
                        wrist_image,
                        wrist_wall_ns,
                        wrist_perf_ns,
                        wrist_rs_ts,
                    )

            preview = np.hstack(
                [
                    self._label_image(self._preview_image(self.external), "external D435"),
                    self._label_image(self._preview_image(self.wrist), "wrist D405"),
                ]
            )
            status = "REC" if self.recording else "READY"
            color = (0, 0, 255) if self.recording else (0, 180, 0)
            cv2.putText(
                preview,
                status,
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("dataset recorder", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                self.start()
            elif key == ord("e"):
                self.stop()
            elif key == ord("q"):
                break

    @staticmethod
    def _preview_image(cam: CameraRuntime) -> np.ndarray:
        if cam.latest_image is not None:
            return cam.latest_image
        return np.zeros((COLOR_HEIGHT, COLOR_WIDTH, 3), dtype=np.uint8)

    @staticmethod
    def _label_image(image: np.ndarray, label: str) -> np.ndarray:
        out = image.copy()
        cv2.rectangle(out, (0, 0), (COLOR_WIDTH, 34), (0, 0, 0), -1)
        cv2.putText(
            out,
            label,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return out


def main() -> None:
    recorder = EpisodeRecorder()
    try:
        recorder.run()
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
