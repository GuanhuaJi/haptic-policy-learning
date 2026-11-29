#!/usr/bin/env python3
"""Small dependency-free server for force phase annotation."""

from __future__ import annotations

import argparse
import base64
import csv
import hmac
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_BATCHES = [
    REPO_ROOT / "batch_20260812-172247",
    REPO_ROOT / "batch_20260812-221913",
]
ANNOTATION_DIR = APP_DIR / "annotations"
MODEL_DATA_DIR = APP_DIR / "model_data"
BROWSER_VIDEO_CACHE_DIR = APP_DIR / ".video_cache" / "h264_480p_v2"
EPISODE_RE = re.compile(r"^episode_\d{6}$")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class AnnotationApp:
    def __init__(self, batch_paths: list[Path]):
        self.batches: dict[str, Path] = {}
        self.metadata: dict[str, dict] = {}
        self.video_cache_lock = threading.Lock()
        for path in batch_paths:
            resolved = path.resolve()
            metadata_path = resolved / "batch_metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"batch metadata not found: {metadata_path}")
            metadata = read_json(metadata_path)
            batch_id = metadata.get("batch_id", resolved.name)
            if batch_id in self.batches:
                raise ValueError(f"duplicate batch id: {batch_id}")
            self.batches[batch_id] = resolved
            self.metadata[batch_id] = metadata

    def batch_path(self, batch_id: str) -> Path:
        try:
            return self.batches[batch_id]
        except KeyError as exc:
            raise ValueError("unknown batch") from exc

    def annotation_path(self, batch_id: str, episode_id: str) -> Path:
        return ANNOTATION_DIR / batch_id / f"{episode_id}.json"

    def model_data_path(self, batch_id: str, episode_id: str) -> Path:
        return MODEL_DATA_DIR / batch_id / f"{episode_id}.npz"

    def outcome(self, batch_id: str, episode_id: str) -> str:
        for item in self.metadata[batch_id].get("episodes", []):
            if item.get("episode_id") == episode_id:
                return str(item.get("outcome", "unknown"))
        return "unknown"

    def validate_episode(self, batch_id: str, episode_id: str) -> Path:
        batch = self.batch_path(batch_id)
        if not EPISODE_RE.fullmatch(episode_id):
            raise ValueError("invalid episode id")
        episode = batch / episode_id
        if not episode.is_dir():
            raise ValueError("episode not found")
        return episode

    def batch_summaries(self) -> list[dict]:
        result = []
        for batch_id, metadata in self.metadata.items():
            episodes = metadata.get("episodes", [])
            annotated = sum(
                self.annotation_path(batch_id, item.get("episode_id", "")).is_file()
                for item in episodes
            )
            result.append(
                {
                    "batch_id": batch_id,
                    "episode_count": len(episodes),
                    "success_count": sum(item.get("outcome") == "success" for item in episodes),
                    "fail_count": sum(item.get("outcome") == "fail" for item in episodes),
                    "annotated_count": annotated,
                }
            )
        return result

    def episodes(self, batch_id: str) -> list[dict]:
        self.batch_path(batch_id)
        result = []
        for item in self.metadata[batch_id].get("episodes", []):
            episode_id = item.get("episode_id", "")
            if not EPISODE_RE.fullmatch(episode_id):
                continue
            csv_path = self.batches[batch_id] / episode_id / "robot_control.csv"
            annotation_path = self.annotation_path(batch_id, episode_id)
            annotation = read_json(annotation_path) if annotation_path.is_file() else None
            result.append(
                {
                    "episode_id": episode_id,
                    "outcome": item.get("outcome", "unknown"),
                    "status": item.get("status", "unknown"),
                    "has_force": csv_path.is_file(),
                    "annotated": annotation is not None,
                    "split_row_index": annotation.get("split_row_index") if annotation else None,
                    "updated_at": annotation.get("updated_at") if annotation else None,
                    "annotation_source": annotation.get("annotation_source", "manual") if annotation else None,
                    "review_status": annotation.get("review_status", "reviewed") if annotation else None,
                    "confidence": annotation.get("confidence") if annotation else None,
                }
            )
        return result

    def force(self, batch_id: str, episode_id: str) -> dict:
        episode = self.validate_episode(batch_id, episode_id)
        csv_path = episode / "robot_control.csv"
        if not csv_path.is_file():
            raise FileNotFoundError("robot_control.csv not found")

        columns = [
            "corrected_Fx_N", "corrected_Fy_N", "corrected_Fz_N",
            "Fx_N", "Fy_N", "Fz_N",
        ]
        rows: list[int] = []
        times: list[float] = []
        values = {name: [] for name in columns}
        first_perf_ns: int | None = None
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [name for name in columns if name not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"missing force columns: {', '.join(missing)}")
            for fallback_index, row in enumerate(reader):
                try:
                    row_index = int(row.get("row_index", fallback_index))
                    perf_ns = int(row["t_perf_ns"])
                    parsed = {name: float(row[name]) for name in columns}
                except (KeyError, TypeError, ValueError):
                    continue
                if not all(math.isfinite(value) for value in parsed.values()):
                    continue
                if first_perf_ns is None:
                    first_perf_ns = perf_ns
                rows.append(row_index)
                times.append((perf_ns - first_perf_ns) / 1_000_000_000)
                for name, value in parsed.items():
                    values[name].append(value)

        annotation_path = self.annotation_path(batch_id, episode_id)
        annotation = read_json(annotation_path) if annotation_path.is_file() else None
        video = self.video_timing(episode, first_perf_ns)
        return {
            "batch_id": batch_id,
            "episode_id": episode_id,
            "sample_count": len(rows),
            "row_index": rows,
            "time_sec": times,
            "force": values,
            "annotation": annotation,
            "video": video,
        }

    def video_timing(self, episode: Path, force_start_perf_ns: int | None) -> dict | None:
        frames_path = episode / "external_frames.csv"
        video_path = episode / "external.mp4"
        if force_start_perf_ns is None or not frames_path.is_file() or not video_path.is_file():
            return None
        first_frame_ns = None
        last_frame_ns = None
        frame_count = 0
        with frames_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    capture_ns = int(row["t_capture_perf_ns"])
                except (KeyError, TypeError, ValueError):
                    continue
                if first_frame_ns is None:
                    first_frame_ns = capture_ns
                last_frame_ns = capture_ns
                frame_count += 1
        if first_frame_ns is None or last_frame_ns is None:
            return None
        return {
            "camera": "external",
            "frame_count": frame_count,
            "duration_sec": (last_frame_ns - first_frame_ns) / 1_000_000_000,
            "force_to_video_offset_sec": (force_start_perf_ns - first_frame_ns) / 1_000_000_000,
        }

    def browser_video_path(self, batch_id: str, episode_id: str, camera: str) -> Path:
        episode = self.validate_episode(batch_id, episode_id)
        if camera not in {"external", "wrist"}:
            raise ValueError("invalid camera")
        source = episode / f"{camera}.mp4"
        if not source.is_file():
            raise FileNotFoundError(f"{camera}.mp4 not found")
        target = BROWSER_VIDEO_CACHE_DIR / batch_id / f"{episode_id}_{camera}.mp4"
        if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            return target
        with self.video_cache_lock:
            if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{target.stem}.", suffix=".mp4", dir=target.parent
            )
            os.close(fd)
            temporary = Path(temporary_name)
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(source),
                        "-map", "0:v:0", "-an",
                        "-vf", "scale=480:-2:flags=fast_bilinear",
                        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "fastdecode",
                        "-threads", "0", "-crf", "27", "-pix_fmt", "yuv420p",
                        "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
                        "-movflags", "+faststart",
                        str(temporary),
                    ],
                    check=True,
                )
                os.replace(temporary, target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
        return target

    def save_annotation(self, payload: dict, *, update_manifest: bool = True) -> dict:
        batch_id = str(payload.get("batch_id", ""))
        episode_id = str(payload.get("episode_id", ""))
        self.validate_episode(batch_id, episode_id)
        split = payload.get("split_row_index")
        if isinstance(split, bool) or not isinstance(split, int):
            raise ValueError("split_row_index must be an integer")

        force_data = self.force(batch_id, episode_id)
        count = force_data["sample_count"]
        if not 0 <= split <= count:
            raise ValueError(f"split_row_index must be between 0 and {count}")
        rows = force_data["row_index"]
        times = force_data["time_sec"]
        split_source_row = rows[split] if split < count else None
        split_time = times[split] if split < count else (times[-1] if times else None)
        note = str(payload.get("note", "")).strip()[:1000]
        annotation_source = str(payload.get("annotation_source", "manual"))
        if annotation_source not in {"manual", "auto_hexkey_v1"}:
            raise ValueError("invalid annotation_source")
        confidence_value = payload.get("confidence")
        if confidence_value is None:
            confidence = None
        else:
            confidence = float(confidence_value)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be between 0 and 1")
        detector_details = payload.get("detector_details")
        if detector_details is not None and not isinstance(detector_details, dict):
            raise ValueError("detector_details must be an object")
        now = datetime.now(timezone.utc).isoformat()
        model_path = self.model_data_path(batch_id, episode_id)
        record = {
            "schema_version": 1,
            "batch_id": batch_id,
            "episode_id": episode_id,
            "sample_count": count,
            "split_row_index": split,
            "split_source_row_index": split_source_row,
            "split_time_sec": split_time,
            "label_rule": "samples with position < split_row_index are class 0; samples at or after it are class 1",
            "class_intervals": [
                {
                    "class_id": 0,
                    "label": "insertion",
                    "start_position": 0,
                    "end_position_exclusive": split,
                },
                {
                    "class_id": 1,
                    "label": "rotation",
                    "start_position": split,
                    "end_position_exclusive": count,
                },
            ],
            "note": note,
            "annotation_source": annotation_source,
            "review_status": "reviewed" if annotation_source == "manual" else "needs_review",
            "confidence": confidence,
            "detector_details": detector_details,
            "model_data_path": str(Path("model_data") / model_path.relative_to(MODEL_DATA_DIR)),
            "model_arrays": {
                "features": [count, 4],
                "labels": [count],
                "corrected_force": [count, 3],
                "raw_force": [count, 3],
            },
            "updated_at": now,
        }
        path = self.annotation_path(batch_id, episode_id)
        if path.is_file():
            existing = read_json(path)
            record["created_at"] = existing.get("created_at", now)
        else:
            record["created_at"] = now
        self.write_model_data(force_data, split, model_path)
        write_json_atomic(path, record)
        if update_manifest:
            self.write_model_manifest()
        return record

    def write_model_data(self, force_data: dict, split: int, path: Path) -> None:
        force = force_data["force"]
        corrected = np.column_stack(
            [force["corrected_Fx_N"], force["corrected_Fy_N"], force["corrected_Fz_N"]]
        ).astype(np.float32, copy=False)
        raw = np.column_stack([force["Fx_N"], force["Fy_N"], force["Fz_N"]]).astype(
            np.float32, copy=False
        )
        magnitude = np.linalg.norm(corrected, axis=1, keepdims=True).astype(np.float32)
        features = np.concatenate([corrected, magnitude], axis=1)
        labels = np.ones((corrected.shape[0],), dtype=np.int64)
        labels[:split] = 0
        write_npz_atomic(
            path,
            features=features,
            labels=labels,
            corrected_force=corrected,
            raw_force=raw,
            force_magnitude=magnitude[:, 0],
            time_sec=np.asarray(force_data["time_sec"], dtype=np.float64),
            row_index=np.asarray(force_data["row_index"], dtype=np.int64),
            feature_names=np.asarray(
                ["corrected_Fx_N", "corrected_Fy_N", "corrected_Fz_N", "force_magnitude_N"]
            ),
            class_names=np.asarray(["insertion", "rotation"]),
        )

    def write_model_manifest(self) -> None:
        episodes = []
        for batch_id in self.batches:
            annotation_dir = ANNOTATION_DIR / batch_id
            if not annotation_dir.is_dir():
                continue
            for annotation_path in sorted(annotation_dir.glob("episode_*.json")):
                annotation = read_json(annotation_path)
                episode_id = str(annotation.get("episode_id", ""))
                model_path = self.model_data_path(batch_id, episode_id)
                if not EPISODE_RE.fullmatch(episode_id) or not model_path.is_file():
                    continue
                episodes.append(
                    {
                        "batch_id": batch_id,
                        "episode_id": episode_id,
                        "outcome": self.outcome(batch_id, episode_id),
                        "sample_count": int(annotation["sample_count"]),
                        "split_row_index": int(annotation["split_row_index"]),
                        "path": str(model_path.relative_to(MODEL_DATA_DIR)),
                    }
                )
        manifest = {
            "schema_version": 1,
            "feature_names": [
                "corrected_Fx_N",
                "corrected_Fy_N",
                "corrected_Fz_N",
                "force_magnitude_N",
            ],
            "classes": {"0": "insertion", "1": "rotation"},
            "episodes": episodes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(MODEL_DATA_DIR / "manifest.json", manifest)


class Handler(SimpleHTTPRequestHandler):
    app: AnnotationApp
    access_token: str | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP_DIR / "static"), **kwargs)

    def send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message: str, status: int) -> None:
        self.send_json({"error": message}, status)

    def authorized(self) -> bool:
        if self.access_token is None:
            return True
        authorization = self.headers.get("Authorization", "")
        if not authorization.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(authorization[6:], validate=True).decode("utf-8")
            username, password = decoded.split(":", 1)
        except (ValueError, UnicodeDecodeError):
            return False
        return hmac.compare_digest(username, "annotator") and hmac.compare_digest(
            password, self.access_token
        )

    def send_unauthorized(self) -> None:
        if urlparse(self.path).path.startswith("/api/"):
            body = b'{"error":"authentication required"}'
            content_type = "application/json; charset=utf-8"
        else:
            body = b"Authentication required"
            content_type = "text/plain; charset=utf-8"
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("WWW-Authenticate", 'Basic realm="Force Annotation", charset="UTF-8"')
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_video(self, batch_id: str, episode_id: str, camera: str) -> None:
        path = self.app.browser_video_path(batch_id, episode_id, camera)
        size = path.stat().st_size
        start = 0
        end = size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match:
                self.send_error_json("invalid byte range", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            start_text, end_text = match.groups()
            if not start_text and not end_text:
                self.send_error_json("invalid byte range", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if not start_text:
                suffix = int(end_text)
                start = max(0, size - suffix)
            else:
                start = int(start_text)
            if end_text and start_text:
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
        if not self.authorized():
            self.send_unauthorized()
            return
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/video":
                self.serve_video(
                    query.get("batch", [""])[0],
                    query.get("episode", [""])[0],
                    query.get("camera", ["external"])[0],
                )
                return
            if parsed.path == "/api/video/prefetch":
                video_path = self.app.browser_video_path(
                    query.get("batch", [""])[0],
                    query.get("episode", [""])[0],
                    query.get("camera", ["external"])[0],
                )
                self.send_json({"ready": True, "size_bytes": video_path.stat().st_size})
                return
            if parsed.path == "/api/batches":
                self.send_json({"batches": self.app.batch_summaries()})
                return
            if parsed.path == "/api/episodes":
                batch_id = query.get("batch", [""])[0]
                self.send_json({"episodes": self.app.episodes(batch_id)})
                return
            if parsed.path == "/api/force":
                batch_id = query.get("batch", [""])[0]
                episode_id = query.get("episode", [""])[0]
                self.send_json(self.app.force(batch_id, episode_id))
                return
        except FileNotFoundError as exc:
            self.send_error_json(str(exc), HTTPStatus.NOT_FOUND)
            return
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self.send_error_json(f"internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self.authorized():
            self.send_unauthorized()
            return
        parsed = urlparse(self.path)
        if parsed.path != "/api/annotations":
            self.send_error_json("not found", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 64_000:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            self.send_json({"annotation": self.app.save_annotation(payload)})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self.send_error_json(f"internal error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Force insertion/rotation annotation UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--batch", action="append", type=Path, dest="batches")
    parser.add_argument(
        "--access-token",
        help="Basic-auth password (username is 'annotator'); generated automatically for non-loopback hosts",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="disable authentication, including on non-loopback hosts",
    )
    args = parser.parse_args()
    app = AnnotationApp(args.batches or DEFAULT_BATCHES)
    Handler.app = app
    loopback_hosts = {"127.0.0.1", "localhost", "::1"}
    access_token = args.access_token
    if args.no_auth:
        access_token = None
    elif args.host not in loopback_hosts and not access_token:
        access_token = secrets.token_urlsafe(24)
    Handler.access_token = access_token
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Force annotation UI: http://{args.host}:{args.port}")
    if access_token:
        print("Authentication username: annotator")
        print(f"Authentication password: {access_token}")
    print("Batches:")
    for batch_id, path in app.batches.items():
        print(f"  {batch_id}: {path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
