#!/usr/bin/env python3
"""Lightweight robot-side episode logger for FANUC control data."""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional


class RobotEpisodeLogger:
    HEADER = [
        "row_index",
        "t_wall_ns",
        "t_perf_ns",
        "t_iso",
        "win_packet_index",
        "win_t_sec",
        "win_x_mm",
        "win_y_mm",
        "win_z_mm",
        "win_roll_deg",
        "win_valid",
        "win_grip_open",
        "win_grip_close",
        "win_age_ms",
        "curr_x_m",
        "curr_y_m",
        "curr_z_m",
        "Vx_m_s",
        "Vy_m_s",
        "Vz_m_s",
        "Fx_N",
        "Fy_N",
        "Fz_N",
        "wire_Fx_N",
        "wire_Fy_N",
        "wire_Fz_N",
        "corrected_Fx_N",
        "corrected_Fy_N",
        "corrected_Fz_N",
        "Tx_Nm",
        "Ty_Nm",
        "Tz_Nm",
        "target_x_m",
        "target_y_m",
        "target_z_m",
        "target_yaw_deg",
        "cmd_sent",
    ]

    def __init__(self) -> None:
        self.recording = False
        self.episode_id = ""
        self.episode_dir: Optional[Path] = None
        self._control_file: Optional[object] = None
        self._control_writer: Optional[csv.writer] = None
        self._events_file: Optional[object] = None
        self._events_writer: Optional[csv.writer] = None
        self._row_index = 0
        self._metadata: dict = {}

    def start(
        self,
        *,
        episode_id: str,
        episode_dir: Path | str,
        request_id: str,
        request_wall_ns: int,
        request_perf_ns: int,
    ) -> tuple[int, int]:
        if self.recording:
            raise RuntimeError(f"robot logger is already recording {self.episode_id}")

        self.episode_id = str(episode_id)
        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)

        start_wall_ns = time.time_ns()
        start_perf_ns = time.perf_counter_ns()

        self._events_file = (self.episode_dir / "robot_events.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._events_writer = csv.writer(self._events_file)
        self._events_writer.writerow(["t_event_wall_ns", "t_event_perf_ns", "event"])
        self._events_writer.writerow([start_wall_ns, start_perf_ns, "start"])
        self._events_file.flush()

        self._control_file = (self.episode_dir / "robot_control.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._control_writer = csv.writer(self._control_file)
        self._control_writer.writerow(self.HEADER)
        self._row_index = 0

        self._metadata = {
            "episode_id": self.episode_id,
            "episode_dir": str(self.episode_dir),
            "request_id": request_id,
            "t_request_start_wall_ns": request_wall_ns,
            "t_request_start_perf_ns": request_perf_ns,
            "t_robot_start_wall_ns": start_wall_ns,
            "t_robot_start_perf_ns": start_perf_ns,
            "wall_start": datetime.now().isoformat(timespec="milliseconds"),
            "robot_control": "robot_control.csv",
            "robot_events": "robot_events.csv",
        }

        self.recording = True
        print(f"[robot-recorder] started {self.episode_dir}")
        return start_wall_ns, start_perf_ns

    def stop(
        self,
        *,
        request_id: str,
        request_wall_ns: int,
        request_perf_ns: int,
        status: str = "complete",
    ) -> tuple[str, int, int]:
        if not self.recording:
            raise RuntimeError("robot logger is not recording")
        assert self.episode_dir is not None

        stop_wall_ns = time.time_ns()
        stop_perf_ns = time.perf_counter_ns()
        episode_id = self.episode_id

        if self._events_writer is not None:
            event = "discard" if status == "discarded" else "end"
            self._events_writer.writerow([stop_wall_ns, stop_perf_ns, event])
        if self._events_file is not None:
            self._events_file.flush()
            self._events_file.close()
            self._events_file = None
            self._events_writer = None

        if self._control_file is not None:
            self._control_file.flush()
            self._control_file.close()
            self._control_file = None
            self._control_writer = None

        self._metadata.update(
            {
                "stop_request_id": request_id,
                "t_request_stop_wall_ns": request_wall_ns,
                "t_request_stop_perf_ns": request_perf_ns,
                "t_robot_stop_wall_ns": stop_wall_ns,
                "t_robot_stop_perf_ns": stop_perf_ns,
                "wall_stop": datetime.now().isoformat(timespec="milliseconds"),
                "status": status,
                "duration_robot_perf_ns": stop_perf_ns
                - int(self._metadata["t_robot_start_perf_ns"]),
                "robot_control_rows": self._row_index,
            }
        )
        with (self.episode_dir / "robot_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(self._metadata, f, indent=2)

        print(f"[robot-recorder] stopped {self.episode_dir} status={status}")
        self.recording = False
        self.episode_id = ""
        self.episode_dir = None
        return episode_id, stop_wall_ns, stop_perf_ns

    def close(self) -> None:
        if self.recording:
            self.stop(
                request_id="close",
                request_wall_ns=time.time_ns(),
                request_perf_ns=time.perf_counter_ns(),
            )

    def write_control_cycle(
        self,
        *,
        win_packet_index: int,
        win_t_sec: float,
        win_x_mm: float,
        win_y_mm: float,
        win_z_mm: float,
        win_roll_deg: float,
        win_valid: int,
        win_grip_open: int,
        win_grip_close: int,
        win_age_ms: float | str,
        curr_x_m: float,
        curr_y_m: float,
        curr_z_m: float,
        Vx_m_s: float,
        Vy_m_s: float,
        Vz_m_s: float,
        Fx_N: float,
        Fy_N: float,
        Fz_N: float,
        Tx_Nm: float,
        Ty_Nm: float,
        Tz_Nm: float,
        target_x_m: float,
        target_y_m: float,
        target_z_m: float,
        target_yaw_deg: float,
        cmd_sent: bool,
        wire_Fx_N: float = 0.0,
        wire_Fy_N: float = 0.0,
        wire_Fz_N: float = 0.0,
        corrected_Fx_N: float | None = None,
        corrected_Fy_N: float | None = None,
        corrected_Fz_N: float | None = None,
    ) -> None:
        if not self.recording or self._control_writer is None:
            return
        if corrected_Fx_N is None:
            corrected_Fx_N = Fx_N
        if corrected_Fy_N is None:
            corrected_Fy_N = Fy_N
        if corrected_Fz_N is None:
            corrected_Fz_N = Fz_N

        self._control_writer.writerow(
            [
                self._row_index,
                time.time_ns(),
                time.perf_counter_ns(),
                datetime.now().isoformat(timespec="milliseconds"),
                win_packet_index,
                win_t_sec,
                win_x_mm,
                win_y_mm,
                win_z_mm,
                win_roll_deg,
                int(win_valid),
                int(win_grip_open),
                int(win_grip_close),
                win_age_ms,
                curr_x_m,
                curr_y_m,
                curr_z_m,
                Vx_m_s,
                Vy_m_s,
                Vz_m_s,
                Fx_N,
                Fy_N,
                Fz_N,
                wire_Fx_N,
                wire_Fy_N,
                wire_Fz_N,
                corrected_Fx_N,
                corrected_Fy_N,
                corrected_Fz_N,
                Tx_Nm,
                Ty_Nm,
                Tz_Nm,
                target_x_m,
                target_y_m,
                target_z_m,
                target_yaw_deg,
                1 if cmd_sent else 0,
            ]
        )
        self._row_index += 1
