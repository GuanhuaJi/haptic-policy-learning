#!/usr/bin/env python3
"""Modbus RTU gripper control utility for Z-EFG-130 style register maps.

Register map reference from the provided protocol excerpt.
All addresses below are zero-based Modbus holding-register addresses.
Floats use IEEE-754 32-bit encoding split across two 16-bit registers.
Example: 90.0 mm/s -> 0x42B40000 -> registers (17076, 0).

Core control registers
======================
0x0000  Initialization                R/W int    Write 1 to initialize
0x0001  Reserved                      R/W int
0x0002  Clamping position             R/W float  Unit: mm, range: 0..130
0x0004  Clamping speed                R/W float  Unit: mm/s, range: 1..200
0x0006  Clamping current              R/W float  Unit: A
0x0016  Motor enable                  R/W int    0=disable, 1=enable
0x0017  Clamping point control        R/W int    Select communication trigger point, 1..4
0x0019  Clamping mode                 R/W int    0=disable object-grab mode, 1=enable

Status / feedback registers
===========================
0x0040  Initialization status         R   int    0=not initialized, 5=done
0x0041  Gripping status feedback      R   int    0=in place, 1=in motion, 2=clamping, 3=dropped
0x0042  Gripping position feedback    R   float  Unit: mm
0x0044  Clamping speed feedback       R   float  Unit: mm/s
0x0046  Holding current feedback      R   float  Unit: A
0x0050  Error / warning information   R   int/bitfield according to vendor docs

Configuration registers
=======================
0x0080  ID                            R/W int    1..247, effective after save + restart
0x0081  Baud rate                     R/W int    4 means 115200 in the provided table
0x0082  Initialization direction      R/W int    0=open calibration, 1=closed calibration
0x0083  Automatic initialization      R/W int    Power-on auto initialization setting
0x0084  Save parameters               R/W int    Write 1 to save, becomes 0 after success
0x0085  Restore defaults              R/W int    Write 1 to restore defaults, becomes 0 after success
0x0090  I/O mode switch               R/W int    0=off, 1=on

Clamping point parameter presets
================================
0x0100  Point 1 distance              R/W float  mm
0x0102  Point 1 speed                 R/W float  mm/s
0x0108  Point 1 current               R/W float  A
0x010C  Point 2 distance              R/W float  mm
0x010E  Point 2 speed                 R/W float  mm/s
0x0114  Point 2 current               R/W float  A
0x0118  Point 3 distance              R/W float  mm
0x011A  Point 3 speed                 R/W float  mm/s
0x0120  Point 3 current               R/W float  A
0x0124  Point 4 distance              R/W float  mm
0x0126  Point 4 speed                 R/W float  mm/s
0x012C  Point 4 current               R/W float  A
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import struct
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO

SERIAL_DEVICE = "/dev/ttyUSB0"
SLAVE_ADDRESS = "1"
BAUDRATE = "115200"
PARITY = "none"
DEFAULT_INTERVAL_SEC = 1.0
DEFAULT_SPEED_MM_S = 90.0
DEFAULT_CURRENT_A = 0.50
DEFAULT_OPEN_POSITION_MM = 130.0
DEFAULT_CLOSE_POSITION_MM = 0.0
DEFAULT_LOG_PATH = "/home/msc/Desktop/FANUC85_Control/gripper-test.log"
DEFAULT_INIT_TIMEOUT_SEC = 20.0
DEFAULT_INIT_POLL_SEC = 0.5
DEFAULT_CONTACT_TIMEOUT_SEC = 3.0
DEFAULT_GRASP_STEP_MM = 5.0
DEFAULT_GRASP_CHECK_INTERVAL_SEC = 0.25
DEFAULT_CONTACT_CURRENT_THRESHOLD_A = 0.08
DEFAULT_MOTION_SETTLE_SEC = 0.10
MIN_POSITION_MM = 0.0
MAX_POSITION_MM = 130.0
MIN_SPEED_MM_S = 1.0
MAX_SPEED_MM_S = 200.0
MIN_CURRENT_A = 0.0
MAX_CURRENT_A = 2.0

REG_INIT = 0x0000
REG_POSITION = 0x0002
REG_SPEED = 0x0004
REG_CURRENT = 0x0006
REG_MOTOR_ENABLE = 0x0016
REG_POINT_CONTROL = 0x0017
REG_CLAMPING_MODE = 0x0019
REG_INIT_STATUS = 0x0040
REG_GRIP_STATUS = 0x0041
REG_GRIP_POSITION_FB = 0x0042
REG_SPEED_FB = 0x0044
REG_CURRENT_FB = 0x0046
REG_ERROR_WARNING = 0x0050
REG_ID = 0x0080
REG_BAUD = 0x0081
REG_INIT_DIRECTION = 0x0082
REG_AUTO_INIT = 0x0083
REG_SAVE_PARAMS = 0x0084
REG_RESTORE_DEFAULTS = 0x0085
REG_IO_MODE = 0x0090

POINT_DISTANCE_REGS = {1: 0x0100, 2: 0x010C, 3: 0x0118, 4: 0x0124}
POINT_SPEED_REGS = {1: 0x0102, 2: 0x010E, 3: 0x011A, 4: 0x0126}
POINT_CURRENT_REGS = {1: 0x0108, 2: 0x0114, 3: 0x0120, 4: 0x012C}

GRIP_STATUS_TEXT = {
    0: "in place",
    1: "in motion",
    2: "clamping",
    3: "dropped",
}
INIT_STATUS_TEXT = {
    0: "not initialized",
    5: "initialization completed",
}


class MbpollError(RuntimeError):
    pass


@dataclass(frozen=True)
class RegisterWrite:
    address: int
    values: tuple[int, ...]
    label: str


@dataclass(frozen=True)
class RegisterRead:
    address: int
    count: int
    label: str
    value_type: str




def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_line(message: str, log_fp: TextIO | None) -> None:
    line = f"[{timestamp()}] {message}"
    print(line, flush=True)
    if log_fp is not None:
        print(line, file=log_fp, flush=True)


def float_to_registers(value: float) -> tuple[int, int]:
    packed = struct.pack(">f", value)
    first, second = struct.unpack(">HH", packed)
    return first, second


def registers_to_float(registers: list[int]) -> float:
    if len(registers) != 2:
        raise ValueError(f"Float decode requires exactly 2 registers, got {len(registers)}")
    packed = struct.pack(">HH", registers[0], registers[1])
    return struct.unpack(">f", packed)[0]


def int_to_registers(value: int) -> tuple[int]:
    if not 0 <= value <= 0xFFFF:
        raise ValueError(f"Integer register value out of range: {value}")
    return (value,)


def normalize_register_address(address_text: str) -> int:
    return int(address_text, 0)


def build_mbpoll_command(address: int, values: tuple[int, ...], sudo: bool) -> list[str]:
    command = [
        "mbpoll",
        "-m",
        "rtu",
        "-a",
        SLAVE_ADDRESS,
        "-b",
        BAUDRATE,
        "-P",
        PARITY,
        "-s",
        "1",
        "-0",
        "-t",
        "4",
        "-r",
        str(address),
        SERIAL_DEVICE,
        *[str(value) for value in values],
    ]
    return (["sudo"] + command) if sudo else command


def build_mbpoll_read_command(address: int, count: int, sudo: bool) -> list[str]:
    command = [
        "mbpoll",
        "-1",
        "-m",
        "rtu",
        "-a",
        SLAVE_ADDRESS,
        "-b",
        BAUDRATE,
        "-P",
        PARITY,
        "-s",
        "1",
        "-0",
        "-t",
        "4",
        "-r",
        str(address),
        "-c",
        str(count),
        SERIAL_DEVICE,
    ]
    return (["sudo"] + command) if sudo else command


def run_command(command: list[str], dry_run: bool, log_fp: TextIO | None) -> subprocess.CompletedProcess[str] | None:
    log_line(f"$ {shlex.join(command)}", log_fp)
    if dry_run:
        return None
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.stdout:
        for line in completed.stdout.splitlines():
            log_line(f"stdout: {line}", log_fp)
    if completed.stderr:
        for line in completed.stderr.splitlines():
            log_line(f"stderr: {line}", log_fp)
    return completed


def run_mbpoll(write: RegisterWrite, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> None:
    log_line(f"write {write.label} at 0x{write.address:04X}: values={write.values}", log_fp)
    completed = run_command(build_mbpoll_command(write.address, write.values, sudo=sudo), dry_run=dry_run, log_fp=log_fp)
    if completed is None:
        return
    if completed.returncode != 0:
        raise MbpollError(
            f"mbpoll failed with exit code {completed.returncode} for {write.label} at 0x{write.address:04X}"
        )


def parse_mbpoll_register_output(stdout_text: str) -> list[int]:
    registers: list[int] = []
    for line in stdout_text.splitlines():
        if "[" not in line or "]" not in line or ":" not in line:
            continue
        match = re.search(r"\]:\s*(-?\d+)", line)
        if match is not None:
            registers.append(int(match.group(1)))
    return registers


def format_read_value(read: RegisterRead, registers: list[int]) -> str:
    if read.value_type == "int":
        value = registers[0]
        if read.address == REG_INIT_STATUS:
            meaning = INIT_STATUS_TEXT.get(value, "initializing / vendor-specific")
            return f"{value} ({meaning})"
        if read.address == REG_GRIP_STATUS:
            meaning = GRIP_STATUS_TEXT.get(value, "vendor-specific")
            return f"{value} ({meaning})"
        return str(value)
    if read.value_type == "float":
        return f"{registers_to_float(registers):.6f}"
    return str(registers)


def read_registers(read: RegisterRead, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> list[int] | None:
    log_line(f"read {read.label} at 0x{read.address:04X}: count={read.count}", log_fp)
    completed = run_command(build_mbpoll_read_command(read.address, read.count, sudo=sudo), dry_run=dry_run, log_fp=log_fp)
    if completed is None:
        return None
    if completed.returncode != 0:
        raise MbpollError(
            f"mbpoll failed with exit code {completed.returncode} for read {read.label} at 0x{read.address:04X}"
        )
    registers = parse_mbpoll_register_output(completed.stdout)
    if len(registers) < read.count:
        log_line(
            f"warning: could not decode {read.label}, expected {read.count} registers but parsed {len(registers)}",
            log_fp,
        )
        return None
    decoded = format_read_value(read, registers[: read.count])
    log_line(f"decoded {read.label}: {decoded}", log_fp)
    return registers[: read.count]


def run_mbpoll_read(read: RegisterRead, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> None:
    read_registers(read, sudo=sudo, dry_run=dry_run, log_fp=log_fp)


def write_float(address: int, value: float, label: str) -> RegisterWrite:
    return RegisterWrite(address=address, values=float_to_registers(value), label=label)


def write_int(address: int, value: int, label: str) -> RegisterWrite:
    return RegisterWrite(address=address, values=int_to_registers(value), label=label)


def build_setup_writes(args: argparse.Namespace) -> list[RegisterWrite]:
    writes: list[RegisterWrite] = []
    if args.enable_motor:
        writes.append(write_int(REG_MOTOR_ENABLE, 1, "motor enable"))
    if args.disable_motor:
        writes.append(write_int(REG_MOTOR_ENABLE, 0, "motor disable"))
    if args.speed is not None:
        writes.append(write_float(REG_SPEED, args.speed, "clamping speed"))
    if args.current is not None:
        writes.append(write_float(REG_CURRENT, args.current, "clamping current"))
    if args.position is not None:
        writes.append(write_float(REG_POSITION, args.position, "clamping position"))
    if args.point_control is not None:
        writes.append(write_int(REG_POINT_CONTROL, args.point_control, "clamping point control"))
    if args.clamping_mode is not None:
        writes.append(write_int(REG_CLAMPING_MODE, args.clamping_mode, "clamping mode"))
    if args.auto_init is not None:
        writes.append(write_int(REG_AUTO_INIT, args.auto_init, "automatic initialization"))
    if args.init_direction is not None:
        writes.append(write_int(REG_INIT_DIRECTION, args.init_direction, "initialization direction"))
    if args.io_mode is not None:
        writes.append(write_int(REG_IO_MODE, args.io_mode, "I/O mode switch"))
    if args.save_params:
        writes.append(write_int(REG_SAVE_PARAMS, 1, "save parameters"))
    if args.restore_defaults:
        writes.append(write_int(REG_RESTORE_DEFAULTS, 1, "restore defaults"))
    if args.point is not None:
        point = args.point
        if args.point_distance is not None:
            writes.append(write_float(POINT_DISTANCE_REGS[point], args.point_distance, f"point {point} distance"))
        if args.point_speed is not None:
            writes.append(write_float(POINT_SPEED_REGS[point], args.point_speed, f"point {point} speed"))
        if args.point_current is not None:
            writes.append(write_float(POINT_CURRENT_REGS[point], args.point_current, f"point {point} current"))
    for address_text, value in args.write_float:
        address = normalize_register_address(address_text)
        writes.append(write_float(address, value, f"custom float write {address_text}"))
    for address_text, value in args.write_int:
        address = normalize_register_address(address_text)
        writes.append(write_int(address, value, f"custom int write {address_text}"))
    return writes


def build_loop_writes(args: argparse.Namespace) -> tuple[RegisterWrite, RegisterWrite]:
    # Some gripper installations report the position axis reversed.
    # If open/close behavior looks swapped, exchange --open-position and --close-position.
    close_write = write_float(REG_POSITION, args.close_position, "loop close position")
    open_write = write_float(REG_POSITION, args.open_position, "loop open position")
    return close_write, open_write


def build_status_reads() -> list[RegisterRead]:
    return [
        RegisterRead(REG_INIT_STATUS, 1, "initialization status", "int"),
        RegisterRead(REG_GRIP_STATUS, 1, "gripping status", "int"),
        RegisterRead(REG_GRIP_POSITION_FB, 2, "gripping position feedback", "float"),
        RegisterRead(REG_SPEED_FB, 2, "clamping speed feedback", "float"),
        RegisterRead(REG_CURRENT_FB, 2, "holding current feedback", "float"),
        RegisterRead(REG_ERROR_WARNING, 1, "error or warning information", "int"),
    ]



def read_grip_status_value(sudo: bool, dry_run: bool, log_fp: TextIO | None) -> int | None:
    registers = read_registers(
        RegisterRead(REG_GRIP_STATUS, 1, "gripping status", "int"),
        sudo=sudo,
        dry_run=dry_run,
        log_fp=log_fp,
    )
    if registers is None:
        return None
    return registers[0]


def read_grip_position_value(sudo: bool, dry_run: bool, log_fp: TextIO | None) -> float | None:
    registers = read_registers(
        RegisterRead(REG_GRIP_POSITION_FB, 2, "gripping position feedback", "float"),
        sudo=sudo,
        dry_run=dry_run,
        log_fp=log_fp,
    )
    if registers is None:
        return None
    return registers_to_float(registers)


def read_holding_current_value(sudo: bool, dry_run: bool, log_fp: TextIO | None) -> float | None:
    registers = read_registers(
        RegisterRead(REG_CURRENT_FB, 2, "holding current feedback", "float"),
        sudo=sudo,
        dry_run=dry_run,
        log_fp=log_fp,
    )
    if registers is None:
        return None
    return registers_to_float(registers)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Control the gripper over Modbus RTU, including initialization, speed/current/position setup, and continuous open-close tests."
    )
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC, help="Seconds between close and open writes. Default: 1.0")
    parser.add_argument("--cycles", type=int, default=0, help="Number of close+open cycles. Use 0 for infinite loop. Default: 0")
    parser.add_argument("--no-loop", action="store_true", help="Apply setup writes only and do not run the continuous open-close loop.")
    parser.add_argument("--close-only", action="store_true", help="Run only the close phase once and return without sending the open phase.")
    parser.add_argument("--no-sudo", action="store_true", help="Run mbpoll directly without sudo.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--motion-settle-sec", type=float, default=DEFAULT_MOTION_SETTLE_SEC, help="Seconds to wait after writing speed/current before sending a position command. Default: 0.10")
    parser.add_argument("--log-file", default=DEFAULT_LOG_PATH, help=f"Path to append logs. Default: {DEFAULT_LOG_PATH}")
    parser.add_argument("--skip-init", action="store_true", help="Skip the automatic initialization that otherwise runs at every start.")
    parser.add_argument("--init-timeout", type=float, default=DEFAULT_INIT_TIMEOUT_SEC, help="Seconds to wait for initialization completion. Default: 20.0")
    parser.add_argument("--read-status", action="store_true", help="Read the main feedback/status registers.")
    parser.add_argument("--read-status-each-cycle", action="store_true", help="Read the main feedback/status registers after each close and each open command.")
    parser.add_argument("--grasp-until-contact", action="store_true", help="Enable clamping mode and stop the loop when gripping status becomes clamping during the close step.")
    parser.add_argument("--grasp-soft", action="store_true", help="Close in small steps and stop when holding current feedback exceeds a threshold.")
    parser.add_argument("--contact-timeout", type=float, default=DEFAULT_CONTACT_TIMEOUT_SEC, help="Seconds to wait for contact detection after a close command. Default: 3.0")
    parser.add_argument("--grasp-step-mm", type=float, default=DEFAULT_GRASP_STEP_MM, help="Step size in mm for soft grasp closing. Default: 5.0")
    parser.add_argument("--grasp-check-interval", type=float, default=DEFAULT_GRASP_CHECK_INTERVAL_SEC, help="Seconds to wait after each soft grasp step before checking feedback. Default: 0.25")
    parser.add_argument("--contact-current-threshold", type=float, default=DEFAULT_CONTACT_CURRENT_THRESHOLD_A, help="Stop soft grasp when holding current feedback reaches this many amps. Default: 0.08")
    parser.add_argument("--enable-motor", action="store_true", help="Write 1 to the motor enable register.")
    parser.add_argument("--disable-motor", action="store_true", help="Write 0 to the motor enable register.")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_MM_S, help="Clamping speed in mm/s written to 0x0004. Default: 90.0")
    parser.add_argument("--current", type=float, default=DEFAULT_CURRENT_A, help="Clamping current in A written to 0x0006. Default: 0.50")
    parser.add_argument("--position", type=float, help="Immediate clamping position in mm written once to 0x0002.")
    parser.add_argument("--open-position", type=float, default=DEFAULT_OPEN_POSITION_MM, help="Open position in mm for the loop. Some installations use the opposite axis direction; swap with --close-position if motion is reversed. Default: 130.0")
    parser.add_argument("--close-position", type=float, default=DEFAULT_CLOSE_POSITION_MM, help="Close position in mm for the loop. Some installations use the opposite axis direction; swap with --open-position if motion is reversed. Default: 0.0")
    parser.add_argument("--point-control", type=int, choices=[1, 2, 3, 4], help="Value for 0x0017 clamping point control.")
    parser.add_argument("--clamping-mode", type=int, choices=[0, 1], help="Value for 0x0019 clamping mode.")
    parser.add_argument("--auto-init", type=int, choices=[0, 1], help="Value for 0x0083 automatic initialization.")
    parser.add_argument("--init-direction", type=int, choices=[0, 1], help="Value for 0x0082 initialization direction.")
    parser.add_argument("--io-mode", type=int, choices=[0, 1], help="Value for 0x0090 I/O mode switch.")
    parser.add_argument("--save-params", action="store_true", help="Write 1 to 0x0084 to save persistent parameters.")
    parser.add_argument("--restore-defaults", action="store_true", help="Write 1 to 0x0085 to restore defaults.")
    parser.add_argument("--point", type=int, choices=[1, 2, 3, 4], help="Preset point index for point parameter writes.")
    parser.add_argument("--point-distance", type=float, help="Distance in mm for the selected preset point.")
    parser.add_argument("--point-speed", type=float, help="Speed in mm/s for the selected preset point.")
    parser.add_argument("--point-current", type=float, help="Current in A for the selected preset point.")
    parser.add_argument("--write-float", nargs=2, action="append", metavar=("ADDR", "VALUE"), default=[], help="Write a custom float to any register address, for example --write-float 0x0004 60.0")
    parser.add_argument("--write-int", nargs=2, action="append", metavar=("ADDR", "VALUE"), default=[], help="Write a custom int to any register address, for example --write-int 0x0016 1")
    args = parser.parse_args()
    args.write_float = [(addr, float(value)) for addr, value in args.write_float]
    args.write_int = [(addr, int(value, 0)) for addr, value in args.write_int]
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.interval <= 0:
        raise ValueError("--interval must be greater than 0")
    if args.cycles < 0:
        raise ValueError("--cycles must be 0 or a positive integer")
    if args.init_timeout <= 0:
        raise ValueError("--init-timeout must be greater than 0")
    if args.motion_settle_sec < 0:
        raise ValueError("--motion-settle-sec must be non-negative")
    if args.contact_timeout <= 0:
        raise ValueError("--contact-timeout must be greater than 0")
    if args.grasp_step_mm <= 0:
        raise ValueError("--grasp-step-mm must be greater than 0")
    if args.grasp_check_interval <= 0:
        raise ValueError("--grasp-check-interval must be greater than 0")
    if args.contact_current_threshold < 0:
        raise ValueError("--contact-current-threshold must be non-negative")
    if not MIN_POSITION_MM <= args.close_position <= MAX_POSITION_MM:
        raise ValueError("--close-position must be within 0..130 mm")
    if not MIN_POSITION_MM <= args.open_position <= MAX_POSITION_MM:
        raise ValueError("--open-position must be within 0..130 mm")
    if args.position is not None and not MIN_POSITION_MM <= args.position <= MAX_POSITION_MM:
        raise ValueError("--position must be within 0..130 mm")
    if args.point is None and any(v is not None for v in (args.point_distance, args.point_speed, args.point_current)):
        raise ValueError("--point is required when setting --point-distance, --point-speed, or --point-current")
    if args.enable_motor and args.disable_motor:
        raise ValueError("Use either --enable-motor or --disable-motor, not both")


def open_log(path_text: str) -> TextIO | None:
    log_path = Path(path_text)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return log_path.open("a", encoding="utf-8")
    except OSError as exc:
        print(f"[{timestamp()}] warning: could not open log file {log_path}: {exc}", flush=True)
        return None


def run_setup_writes(writes: Iterable[RegisterWrite], sudo: bool, dry_run: bool, log_fp: TextIO | None, motion_settle_sec: float = 0.0) -> None:
    wrote_speed_or_current = False
    position_write_pending = False
    for write in writes:
        if write.address in (REG_SPEED, REG_CURRENT):
            wrote_speed_or_current = True
        if write.address == REG_POSITION and wrote_speed_or_current and motion_settle_sec > 0:
            position_write_pending = True
        if position_write_pending:
            log_line(f"waiting {motion_settle_sec:.3f} seconds before position command so the speed/current update can take effect", log_fp)
            if not dry_run:
                time.sleep(motion_settle_sec)
            position_write_pending = False
        run_mbpoll(write, sudo=sudo, dry_run=dry_run, log_fp=log_fp)


def run_status_reads(sudo: bool, dry_run: bool, log_fp: TextIO | None) -> None:
    for read in build_status_reads():
        run_mbpoll_read(read, sudo=sudo, dry_run=dry_run, log_fp=log_fp)


def wait_for_initialization(sudo: bool, dry_run: bool, log_fp: TextIO | None, timeout_sec: float) -> None:
    if dry_run:
        log_line("dry-run: skipping initialization wait", log_fp)
        return
    deadline = time.time() + timeout_sec
    status_read = RegisterRead(REG_INIT_STATUS, 1, "initialization status", "int")
    while time.time() < deadline:
        registers = read_registers(status_read, sudo=sudo, dry_run=False, log_fp=log_fp)
        if registers is not None and registers[0] == 5:
            log_line("initialization completed", log_fp)
            return
        time.sleep(DEFAULT_INIT_POLL_SEC)
    raise TimeoutError(f"Initialization did not complete within {timeout_sec:.1f} seconds")


def wait_for_contact(sudo: bool, dry_run: bool, log_fp: TextIO | None, timeout_sec: float) -> bool:
    if dry_run:
        log_line("dry-run: skipping contact wait", log_fp)
        return False
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        status = read_grip_status_value(sudo=sudo, dry_run=False, log_fp=log_fp)
        if status == 2:
            position = read_grip_position_value(sudo=sudo, dry_run=False, log_fp=log_fp)
            if position is None:
                log_line("contact detected: status=2 (clamping)", log_fp)
            else:
                log_line(f"contact detected: status=2 (clamping), position={position:.3f} mm", log_fp)
            return True
        time.sleep(DEFAULT_INIT_POLL_SEC)
    log_line(f"no contact detected within {timeout_sec:.1f} seconds", log_fp)
    return False


def run_soft_grasp_close(args: argparse.Namespace, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> bool:
    # Soft grasp always walks from open_position toward close_position in small steps.
    # If the real hardware moves in the opposite physical direction, swap those arguments.
    start = args.open_position
    end = args.close_position
    direction = 1.0 if end >= start else -1.0
    step = abs(args.grasp_step_mm) * direction
    target = start
    contact_detected = False
    while (direction > 0 and target < end) or (direction < 0 and target > end):
        target += step
        if direction > 0:
            target = min(target, end)
        else:
            target = max(target, end)
        log_line(f"soft grasp step target: {target:.3f} mm", log_fp)
        run_mbpoll(write_float(REG_POSITION, target, "soft grasp close position"), sudo=sudo, dry_run=dry_run, log_fp=log_fp)
        if dry_run:
            continue
        time.sleep(args.grasp_check_interval)
        current = read_holding_current_value(sudo=sudo, dry_run=False, log_fp=log_fp)
        position = read_grip_position_value(sudo=sudo, dry_run=False, log_fp=log_fp)
        status = read_grip_status_value(sudo=sudo, dry_run=False, log_fp=log_fp)
        if current is not None:
            log_line(f"soft grasp feedback: current={current:.6f} A, threshold={args.contact_current_threshold:.6f} A", log_fp)
            if current >= args.contact_current_threshold:
                if position is None:
                    log_line("soft grasp contact detected by current threshold", log_fp)
                else:
                    log_line(f"soft grasp contact detected by current threshold at position={position:.3f} mm", log_fp)
                contact_detected = True
                break
        if status == 2:
            if position is None:
                log_line("soft grasp contact detected by gripping status=2", log_fp)
            else:
                log_line(f"soft grasp contact detected by gripping status=2 at position={position:.3f} mm", log_fp)
            contact_detected = True
            break
    if not contact_detected:
        log_line("soft grasp close reached final target without contact detection", log_fp)
    return contact_detected


def run_initialization_if_needed(args: argparse.Namespace, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> None:
    if args.skip_init:
        log_line("automatic initialization skipped", log_fp)
        return
    log_line("starting automatic initialization", log_fp)
    run_mbpoll(write_int(REG_INIT, 1, "initialize"), sudo=sudo, dry_run=dry_run, log_fp=log_fp)
    wait_for_initialization(sudo=sudo, dry_run=dry_run, log_fp=log_fp, timeout_sec=args.init_timeout)


def run_loop(args: argparse.Namespace, sudo: bool, dry_run: bool, log_fp: TextIO | None) -> int:
    close_write, open_write = build_loop_writes(args)
    cycle_index = 0
    try:
        while args.cycles == 0 or cycle_index < args.cycles:
            cycle_index += 1
            log_line(f"cycle {cycle_index}: close to {args.close_position:.3f} mm", log_fp)
            contact_detected = False
            if args.grasp_soft:
                contact_detected = run_soft_grasp_close(args=args, sudo=sudo, dry_run=dry_run, log_fp=log_fp)
            else:
                run_mbpoll(close_write, sudo=sudo, dry_run=dry_run, log_fp=log_fp)
                if args.grasp_until_contact:
                    contact_detected = wait_for_contact(sudo=sudo, dry_run=dry_run, log_fp=log_fp, timeout_sec=args.contact_timeout)
            if args.read_status_each_cycle:
                run_status_reads(sudo=sudo, dry_run=dry_run, log_fp=log_fp)
            if contact_detected:
                log_line("stopping loop because contact was detected", log_fp)
                return 0
            if args.close_only:
                log_line("close-only mode: skipping open phase", log_fp)
                return 0
            time.sleep(args.interval)
            log_line(f"cycle {cycle_index}: open to {args.open_position:.3f} mm", log_fp)
            run_mbpoll(open_write, sudo=sudo, dry_run=dry_run, log_fp=log_fp)
            if args.read_status_each_cycle:
                run_status_reads(sudo=sudo, dry_run=dry_run, log_fp=log_fp)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log_line("stopped by user", log_fp)
        return 130
    return 0


def main() -> int:
    args = parse_args()
    validate_args(args)
    sudo = (not args.no_sudo) and os.geteuid() != 0
    log_fp = open_log(args.log_file)
    try:
        log_line("starting gripper control session", log_fp)
        run_initialization_if_needed(args, sudo=sudo, dry_run=args.dry_run, log_fp=log_fp)
        if (args.grasp_until_contact or args.grasp_soft) and args.clamping_mode is None:
            args.clamping_mode = 1
            log_line("contact-detection mode enabled: forcing clamping mode to 1", log_fp)
        setup_writes = build_setup_writes(args)
        run_setup_writes(setup_writes, sudo=sudo, dry_run=args.dry_run, log_fp=log_fp, motion_settle_sec=args.motion_settle_sec)
        if args.read_status:
            run_status_reads(sudo=sudo, dry_run=args.dry_run, log_fp=log_fp)
        if args.no_loop:
            log_line("setup-only run completed", log_fp)
            return 0
        return run_loop(args, sudo=sudo, dry_run=args.dry_run, log_fp=log_fp)
    finally:
        if log_fp is not None:
            log_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
