#!/usr/bin/env python3
"""Uplink line parsing for the teleop protocol (legacy + TWIN1).

Pure, dependency-free parsing so it can be unit-tested offline and imported by
the live controller (``3-admittance_controller_consolidate.py``) without pulling
in its heavy deps. See ``udp_protocal.md`` for the wire contract.

Dispatch rule (per the ratified protocol): if field 0 is the literal version tag
``TWIN1`` it is the new quaternion uplink; otherwise fall back to the legacy
**field-count** forms (6 / 8 / 12), each optionally followed by a trace-frame
integer. This dual-parse lets each side deploy
independently.

``parse_uplink`` returns a normalized dict with a stable schema for both forms:

    format                : "TWIN1" | "legacy"
    t_sec                 : float
    x_mm, y_mm, z_mm      : float
    roll_deg              : float | None   # legacy single yaw; None for TWIN1
    qx, qy, qz, qw        : float | None   # TWIN1 absolute quat; None for legacy
    valid                 : int (0/1)
    grip_open, grip_close : int (0/1)
    grip_speed_mm_s, grip_current_a, grip_grasp_step_mm,
    grip_contact_threshold_a : float | None
    trace_frame           : int (0 when absent)

Returns ``None`` if the line is not a recognized/parseable form (caller should
count it as a reject), mirroring the legacy behavior.
"""
from __future__ import annotations

VERSION_TAG_UPLINK = "TWIN1"
VERSION_TAG_DOWNLINK = "TWIN1R"

# Legacy untagged forms, discriminated by field count.
LEGACY_FIELD_COUNT_BASE = 6        # t, x, y, z, yaw, valid
LEGACY_FIELD_COUNT_GRIP = 8        # + GripOpen, GripClose
LEGACY_FIELD_COUNT_GRIP_CONFIG = 12  # + speed, current, grasp_step, contact_threshold

# TWIN1 forms = legacy forms with the version tag prepended and the single yaw
# replaced by a 4-component quaternion (so each legacy length + 1 tag + 3 extra
# quat fields = legacy + 4).
TWIN1_FIELD_COUNT_BASE = 10        # TWIN1, t, x, y, z, qx, qy, qz, qw, valid
TWIN1_FIELD_COUNT_GRIP = 12        # + GripOpen, GripClose
TWIN1_FIELD_COUNT_GRIP_CONFIG = 16  # + speed, current, grasp_step, contact_threshold


def _split(line_or_parts) -> list[str]:
    if isinstance(line_or_parts, (list, tuple)):
        return [str(p).strip() for p in line_or_parts]
    return [p.strip() for p in str(line_or_parts).split(",")]


def _blank_grip() -> dict:
    return {
        "grip_open": 0,
        "grip_close": 0,
        "grip_speed_mm_s": None,
        "grip_current_a": None,
        "grip_grasp_step_mm": None,
        "grip_contact_threshold_a": None,
    }


def _parse_grip_tail(values: list[float]) -> dict:
    """Interpret an optional grip tail: [] | [open, close] | [open, close, +4]."""
    grip = _blank_grip()
    if len(values) >= 2:
        grip["grip_open"] = int(values[0])
        grip["grip_close"] = int(values[1])
    if len(values) >= 6:
        grip["grip_speed_mm_s"] = float(values[2])
        grip["grip_current_a"] = float(values[3])
        grip["grip_grasp_step_mm"] = float(values[4])
        grip["grip_contact_threshold_a"] = float(values[5])
    return grip


def _parse_twin1(parts: list[str]) -> dict | None:
    trace_frame = 0
    if len(parts) in (11, 13, 17):
        try:
            trace_frame = int(float(parts[-1]))
        except ValueError:
            return None
        parts = parts[:-1]
    n = len(parts)
    if n not in (TWIN1_FIELD_COUNT_BASE, TWIN1_FIELD_COUNT_GRIP, TWIN1_FIELD_COUNT_GRIP_CONFIG):
        return None
    try:
        t_sec = float(parts[1])
        x_mm, y_mm, z_mm = (float(parts[i]) for i in (2, 3, 4))
        qx, qy, qz, qw = (float(parts[i]) for i in (5, 6, 7, 8))
        valid = int(float(parts[9]))
        grip = _parse_grip_tail([float(p) for p in parts[10:]])
    except (ValueError, IndexError):
        return None
    return {
        "format": VERSION_TAG_UPLINK,
        "t_sec": t_sec,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
        "roll_deg": None,
        "qx": qx,
        "qy": qy,
        "qz": qz,
        "qw": qw,
        "valid": valid,
        "trace_frame": trace_frame,
        **grip,
    }


def _parse_legacy(parts: list[str]) -> dict | None:
    trace_frame = 0
    if len(parts) in (7, 9, 13):
        try:
            trace_frame = int(float(parts[-1]))
        except ValueError:
            return None
        parts = parts[:-1]
    n = len(parts)
    if n not in (LEGACY_FIELD_COUNT_BASE, LEGACY_FIELD_COUNT_GRIP, LEGACY_FIELD_COUNT_GRIP_CONFIG):
        return None
    try:
        t_sec = float(parts[0])
        x_mm, y_mm, z_mm = (float(parts[i]) for i in (1, 2, 3))
        roll_deg = float(parts[4])
        valid = int(float(parts[5]))
        grip = _parse_grip_tail([float(p) for p in parts[6:]])
    except (ValueError, IndexError):
        return None
    return {
        "format": "legacy",
        "t_sec": t_sec,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
        "roll_deg": roll_deg,
        "qx": None,
        "qy": None,
        "qz": None,
        "qw": None,
        "valid": valid,
        "trace_frame": trace_frame,
        **grip,
    }


def parse_uplink(line_or_parts) -> dict | None:
    """Parse one uplink line (TWIN1 by tag, else legacy by count). None = reject."""
    parts = _split(line_or_parts)
    if not parts or parts == [""]:
        return None
    if parts[0] == VERSION_TAG_UPLINK:
        return _parse_twin1(parts)
    return _parse_legacy(parts)


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    # legacy 6
    r = parse_uplink("1.5, 10, 20, 30, 45.0, 1")
    assert r["format"] == "legacy" and r["roll_deg"] == 45.0 and r["qx"] is None
    assert r["valid"] == 1 and r["grip_open"] == 0 and r["grip_speed_mm_s"] is None

    # legacy 8 (grip triggers)
    r = parse_uplink("1.5, 10, 20, 30, 45.0, 1, 1, 0")
    assert r["grip_open"] == 1 and r["grip_close"] == 0 and r["grip_speed_mm_s"] is None

    # legacy 12 (grip + config)
    r = parse_uplink("1.5, 10, 20, 30, 45.0, 0, 0, 1, 80, 0.4, 5, 0.05")
    assert r["grip_close"] == 1 and r["grip_speed_mm_s"] == 80.0 and r["grip_current_a"] == 0.4
    assert r["grip_grasp_step_mm"] == 5.0 and r["grip_contact_threshold_a"] == 0.05

    # Legacy 12 plus trace frame.
    r = parse_uplink("1.5, 10, 20, 30, 45.0, 0, 0, 1, 80, 0.4, 5, 0.05, 42")
    assert r["trace_frame"] == 42

    # TWIN1 base 10
    r = parse_uplink("TWIN1, 2.0, 1, 2, 3, 0, 0, 0, 1, 1")
    assert r["format"] == "TWIN1" and r["roll_deg"] is None
    assert (r["qx"], r["qy"], r["qz"], r["qw"]) == (0.0, 0.0, 0.0, 1.0)
    assert r["valid"] == 1 and r["grip_open"] == 0

    # TWIN1 12 (grip triggers)
    r = parse_uplink("TWIN1, 2.0, 1, 2, 3, 0, 0, 0.7071, 0.7071, 1, 0, 1")
    assert r["grip_close"] == 1 and r["grip_open"] == 0 and r["grip_speed_mm_s"] is None
    assert abs(r["qz"] - 0.7071) < 1e-9

    # TWIN1 16 (full)
    r = parse_uplink("TWIN1, 2.0, 1, 2, 3, 0, 0, 0, 1, 1, 1, 0, 80, 0.4, 5, 0.05")
    assert r["grip_open"] == 1 and r["grip_speed_mm_s"] == 80.0 and r["grip_contact_threshold_a"] == 0.05

    # rejects: wrong counts / junk / empty
    assert parse_uplink("1, 2, 3") is None                       # 3 fields
    assert parse_uplink("TWIN1, 1, 2, 3") is None                # TWIN1 wrong count
    assert parse_uplink("TWIN1, a, b, c, d, e, f, g, h, i") is None  # non-numeric
    assert parse_uplink("") is None
    r = parse_uplink("1.5, 10, 20, 30, 45.0, 1, 0")
    assert r["trace_frame"] == 0  # legacy base plus trace frame 0
    assert parse_uplink("1.5, 10, 20, 30, 45.0, 1, 0, 0, 0, 0") is None  # 10 fields is invalid

    # accepts list input too
    r = parse_uplink(["TWIN1", "2.0", "1", "2", "3", "0", "0", "0", "1", "0"])
    assert r["format"] == "TWIN1" and r["valid"] == 0

    print("teleop_protocol self-test: ALL PASS")


if __name__ == "__main__":
    _selftest()
