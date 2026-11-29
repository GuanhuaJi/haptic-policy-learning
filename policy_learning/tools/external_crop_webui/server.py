#!/usr/bin/env python
"""Dependency-light Web UI backend for selecting a fixed external-camera ROI."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = Path(__file__).resolve().parent / "index.html"
DEFAULT_SELECTION = REPO_ROOT / "experiment/hexkey_mix/external_crop_selection.json"
DEFAULT_LOCK = (
    REPO_ROOT
    / "experiment/hexkey_mix/artifacts/state60_30hz_selected_crop_100k"
    / "selection.locked.json"
)
SOURCE_ROOTS = (
    (
        "SingleTurn",
        REPO_ROOT
        / "FANUC85_Control/releases/hexkey-single-20260805/HexkeySingleTurn",
    ),
    (
        "SearchInsert",
        REPO_ROOT
        / "FANUC85_Control/releases/hexkey-single-20260805/HexkeySearchInsert",
    ),
)


def discover_episodes() -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for task, root in SOURCE_ROOTS:
        for episode_dir in sorted(root.glob("episode_*")):
            video = episode_dir / "external.mp4"
            if not video.is_file():
                continue
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                continue
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
            capture.release()
            episodes.append(
                {
                    "id": len(episodes),
                    "task": task,
                    "episode": episode_dir.name,
                    "label": f"{task} / {episode_dir.name}",
                    "video": str(video),
                    "width": width,
                    "height": height,
                    "frames": frames,
                    "fps": fps,
                    "duration": frames / fps if fps > 0 else 0.0,
                }
            )
    if not episodes:
        raise FileNotFoundError("No external.mp4 episodes were found")
    return episodes


def read_frame(episode: dict[str, Any], fraction: float):
    fraction = min(1.0, max(0.0, float(fraction)))
    frame_index = min(
        int(episode["frames"]) - 1,
        max(0, round(fraction * (int(episode["frames"]) - 1))),
    )
    capture = cv2.VideoCapture(str(episode["video"]))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {episode['video']}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not decode frame {frame_index}")
    finally:
        capture.release()
    return frame, frame_index


def validate_bbox(payload: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    x = int(payload["x"])
    y = int(payload["y"])
    crop_width = int(payload["width"])
    crop_height = int(payload["height"])
    if crop_width != crop_height:
        raise ValueError("The ROI must be square to avoid geometric distortion")
    if crop_width <= 224:
        raise ValueError("The source ROI side must be greater than DINO's 224 px input")
    if x < 0 or y < 0 or x + crop_width > width or y + crop_height > height:
        raise ValueError(f"ROI is outside the {width}x{height} source frame")
    return x, y, crop_width, crop_height


class CropServer(ThreadingHTTPServer):
    def __init__(
        self,
        address,
        handler,
        *,
        selection_path: Path,
        lock_path: Path,
    ) -> None:
        super().__init__(address, handler)
        self.episodes = discover_episodes()
        self.selection_path = selection_path
        self.lock_path = lock_path


class Handler(BaseHTTPRequestHandler):
    server: CropServer

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{datetime.now(timezone.utc).isoformat()}] {fmt % args}", flush=True)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_jpeg(self, frame) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        body = encoded.tobytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def episode_from_query(self, query: dict[str, list[str]]) -> dict[str, Any]:
        episode_id = int(query.get("episode", ["0"])[0])
        if not 0 <= episode_id < len(self.server.episodes):
            raise ValueError("Invalid episode id")
        return self.server.episodes[episode_id]

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                body = INDEX_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/episodes":
                public = [
                    {key: value for key, value in episode.items() if key != "video"}
                    for episode in self.server.episodes
                ]
                self.send_json(public)
                return
            if parsed.path == "/api/selection":
                selection = None
                if self.server.selection_path.is_file():
                    selection = json.loads(
                        self.server.selection_path.read_text(encoding="utf-8")
                    )
                self.send_json(
                    {
                        "selection": selection,
                        "locked": self.server.lock_path.is_file(),
                    }
                )
                return
            if parsed.path in {"/api/frame", "/api/preview"}:
                episode = self.episode_from_query(query)
                fraction = float(query.get("fraction", ["0.5"])[0])
                frame, _ = read_frame(episode, fraction)
                if parsed.path == "/api/preview":
                    bbox = validate_bbox(
                        {
                            key: query[key][0]
                            for key in ("x", "y", "width", "height")
                        },
                        int(episode["width"]),
                        int(episode["height"]),
                    )
                    x, y, width, height = bbox
                    frame = frame[y : y + height, x : x + width]
                    frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                self.send_jpeg(frame)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:
            self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            if self.server.lock_path.exists():
                raise ValueError("Selection is locked because dataset generation has started")
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            episode_id = int(payload["episode_id"])
            episode = self.server.episodes[episode_id]
            x, y, width, height = validate_bbox(
                payload, int(episode["width"]), int(episode["height"])
            )
            fraction = min(1.0, max(0.0, float(payload.get("fraction", 0.5))))
            _, frame_index = read_frame(episode, fraction)
            selection = {
                "version": 1,
                "camera": "external",
                "crop_xywh": [x, y, width, height],
                "source_frame_size": [int(episode["width"]), int(episode["height"])],
                "output_image_size": 256,
                "dino_input_size": 224,
                "reference": {
                    "task": episode["task"],
                    "episode": episode["episode"],
                    "frame_index": frame_index,
                    "fraction": fraction,
                },
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.server.selection_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.server.selection_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(selection, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temporary, self.server.selection_path)
            self.send_json({"ok": True, "selection": selection})
        except (KeyError, IndexError, ValueError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:
            self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = CropServer(
        (str(args.host), int(args.port)),
        Handler,
        selection_path=args.selection.resolve(),
        lock_path=args.lock.resolve(),
    )
    print(
        f"External crop UI: http://{args.host}:{args.port} "
        f"({len(server.episodes)} episodes)",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
