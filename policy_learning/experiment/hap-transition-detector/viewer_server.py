#!/usr/bin/env python3
"""Local test-only video/probability viewer with cached H264 streaming."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
STATIC_DIR = APP_DIR / "viewer_static"
VIEWER_DATA_DIR = APP_DIR / "results" / "viewer_data"
VIDEO_CACHE_DIR = REPO_ROOT / "experiment/annotation_force/.video_cache/h264_480p_v2"
DEFAULT_DATASETS = {
    "haptic": REPO_ROOT
    / "experiment/annotation_force/.video_cache/release_build/"
    "hexkey-haptic-annotated-20260814/HexkeyHapticAnnotated200",
    "nonhaptic": REPO_ROOT
    / "experiment/annotation_force/.video_cache/release_build/"
    "hexkey-nonhaptic-annotated-20260814/HexkeyNonhapticAnnotated200",
}
EPISODE_RE = re.compile(r"^episode_\d{6}$")
BATCH_RE = re.compile(r"^batch_\d{8}-\d{6}$")


class ViewerApp:
    def __init__(self, dataset_roots: dict[str, Path], viewer_data: Path):
        self.viewer_data = viewer_data.resolve()
        index_path = self.viewer_data / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Viewer index not found: {index_path}")
        self.index = json.loads(index_path.read_text())
        if not self.index.get("test_only") or self.index.get("split") != "test":
            raise ValueError("Viewer data must be test-only")
        self.episodes: dict[tuple[str, str, str], dict] = {}
        for domain, root in dataset_roots.items():
            resolved = root.resolve()
            manifest_path = resolved / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
            manifest = json.loads(manifest_path.read_text())
            test_entries = {
                (item["batch_id"], item["episode_id"]): item
                for item in manifest["episodes"]
                if item.get("split") == "test"
            }
            expected = self.index["domains"][domain]["episodes"]
            if len(expected) != 20:
                raise ValueError(f"Expected 20 {domain} test episodes, got {len(expected)}")
            for summary in expected:
                batch_id = summary["batch_id"]
                episode_id = summary["episode_id"]
                source = test_entries.get((batch_id, episode_id))
                if source is None:
                    raise ValueError(f"Viewer episode is not in the test split: {domain}/{batch_id}/{episode_id}")
                episode_dir = resolved / source["raw_episode_path"]
                prediction_path = self.viewer_data / summary["prediction_file"]
                if not episode_dir.is_dir() or not prediction_path.is_file():
                    raise FileNotFoundError(f"Missing viewer assets for {domain}/{batch_id}/{episode_id}")
                self.episodes[(domain, batch_id, episode_id)] = {
                    "episode_dir": episode_dir,
                    "prediction_path": prediction_path,
                }
        if len(self.episodes) != 40:
            raise ValueError(f"Expected 40 total test episodes, got {len(self.episodes)}")
        self.video_lock = threading.Lock()

    def episode(self, domain: str, batch_id: str, episode_id: str) -> dict:
        if domain not in {"haptic", "nonhaptic"}:
            raise ValueError("invalid domain")
        if not BATCH_RE.fullmatch(batch_id) or not EPISODE_RE.fullmatch(episode_id):
            raise ValueError("invalid episode identifier")
        try:
            return self.episodes[(domain, batch_id, episode_id)]
        except KeyError as exc:
            raise ValueError("episode is not in the held-out test split") from exc

    def prediction_path(self, domain: str, batch_id: str, episode_id: str) -> Path:
        return self.episode(domain, batch_id, episode_id)["prediction_path"]

    def browser_video_path(self, domain: str, batch_id: str, episode_id: str) -> Path:
        episode_dir = self.episode(domain, batch_id, episode_id)["episode_dir"]
        source = episode_dir / "external.mp4"
        if not source.is_file():
            raise FileNotFoundError(f"External video not found: {source}")
        target = VIDEO_CACHE_DIR / batch_id / f"{episode_id}_external.mp4"
        if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            return target
        with self.video_lock:
            if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.stem}.", suffix=".mp4", dir=target.parent
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-loglevel",
                        "error",
                        "-i",
                        str(source),
                        "-map",
                        "0:v:0",
                        "-an",
                        "-vf",
                        "scale=480:-2:flags=fast_bilinear",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-tune",
                        "fastdecode",
                        "-threads",
                        "0",
                        "-crf",
                        "27",
                        "-pix_fmt",
                        "yuv420p",
                        "-g",
                        "30",
                        "-keyint_min",
                        "30",
                        "-sc_threshold",
                        "0",
                        "-movflags",
                        "+faststart",
                        str(temporary),
                    ],
                    check=True,
                )
                os.replace(temporary, target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
        return target


class Handler(SimpleHTTPRequestHandler):
    app: ViewerApp

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def send_json_bytes(self, body: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message: str, status: HTTPStatus) -> None:
        self.send_json_bytes(json.dumps({"error": message}).encode(), status)

    def serve_video(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or not any(match.groups()):
                self.send_error_json("invalid byte range", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            start_text, end_text = match.groups()
            if not start_text:
                start = max(0, size - int(end_text))
            else:
                start = int(start_text)
            if start_text and end_text:
                end = min(size - 1, int(end_text))
            if start >= size or start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "private, max-age=3600")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    block = handle.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/index":
                self.send_json_bytes(json.dumps(self.app.index).encode())
                return
            if parsed.path in {"/api/prediction", "/api/video"}:
                domain = query.get("domain", [""])[0]
                batch_id = query.get("batch", [""])[0]
                episode_id = query.get("episode", [""])[0]
                if parsed.path == "/api/prediction":
                    self.send_json_bytes(self.app.prediction_path(domain, batch_id, episode_id).read_bytes())
                else:
                    self.serve_video(self.app.browser_video_path(domain, batch_id, episode_id))
                return
            super().do_GET()
        except (ValueError, FileNotFoundError) as exc:
            self.send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except subprocess.CalledProcessError as exc:
            self.send_error_json(f"video conversion failed: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)
        except Exception as exc:
            self.send_error_json(f"internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out transition detector result viewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_DATASETS["haptic"])
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_DATASETS["nonhaptic"])
    parser.add_argument("--viewer-data", type=Path, default=VIEWER_DATA_DIR)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This result viewer is localhost-only")
    app = ViewerApp(
        {"haptic": args.haptic_root, "nonhaptic": args.nonhaptic_root},
        args.viewer_data,
    )
    Handler.app = app
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Transition result viewer: http://{args.host}:{args.port}")
    print("Held-out test episodes: haptic=20, nonhaptic=20")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
