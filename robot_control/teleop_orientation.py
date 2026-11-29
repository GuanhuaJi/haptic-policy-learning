#!/usr/bin/env python3
"""Orientation math for the TWIN1 teleop protocol (pen -> FANUC gripper).

Pure functions, no hardware, no I/O -- this is the math half of the robot-side
TWIN1 migration described in ``udp_protocal.md`` and is meant to be unit-tested
offline before it is wired into ``fanucController.fanucXYZYawConverter`` and the
pedal-latch loop in ``3-admittance_controller_consolidate.py``.

Conventions (must match ``udp_protocal.md``):
  * Quaternions are **scalar-last** ``[x, y, z, w]`` and assumed (or forced)
    unit length.
  * A rotation matrix ``R`` has the body axes as its columns expressed in the
    base frame; ``v_base = R @ v_body``.
  * Pen base frame -> FANUC base frame is the same cyclic permutation already
    used for position:
        FANUC_X = Win_Z,  FANUC_Y = Win_X,  FANUC_Z = Win_Y
    i.e. ``v_fanuc = C @ v_win`` with ``C`` below (a proper rotation, det = +1).
  * Orientation changes basis as a similarity transform: ``R_fanuc = C R_win Cᵀ``.

The pen body-axis directions and the exact pre/post multiplication order for the
relative increment are pinned by the joint alignment test (see protocol doc);
both ``frame="base"`` and ``frame="body"`` deltas are provided so that test can
choose without a code change.
"""
from __future__ import annotations

import math

import numpy as np

# Pen base -> FANUC base (v_fanuc = C @ v_win). Pure cyclic permutation, det +1.
C_PEN_TO_FANUC = np.array(
    [[0.0, 0.0, 1.0],
     [1.0, 0.0, 0.0],
     [0.0, 1.0, 0.0]],
    dtype=float,
)


# --------------------------------------------------------------------------- #
# Quaternion primitives (scalar-last [x, y, z, w])
# --------------------------------------------------------------------------- #
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if n == 0.0:
        raise ValueError("cannot normalize a zero quaternion")
    return q / n


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a*b, scalar-last. Applies b first, then a."""
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=float,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate; equals the inverse for a unit quaternion."""
    x, y, z, w = (float(v) for v in q)
    return np.array([-x, -y, -z, w], dtype=float)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit scalar-last quaternion (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    m00, m11, m22 = R[0, 0], R[1, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([x, y, z, w], dtype=float))


# --------------------------------------------------------------------------- #
# Pen base -> FANUC base (basis change of a rotation)
# --------------------------------------------------------------------------- #
def fanuc_from_pen_matrix(R_win: np.ndarray) -> np.ndarray:
    """R_fanuc = C @ R_win @ Cᵀ."""
    R_win = np.asarray(R_win, dtype=float)
    return C_PEN_TO_FANUC @ R_win @ C_PEN_TO_FANUC.T


def fanuc_from_pen_quat(q_win: np.ndarray) -> np.ndarray:
    return matrix_to_quat(fanuc_from_pen_matrix(quat_to_matrix(q_win)))


# --------------------------------------------------------------------------- #
# Relative increment (robot side owns the pedal latch)
# --------------------------------------------------------------------------- #
def relative_target_quat(
    q0_pen: np.ndarray,
    q_now_pen: np.ndarray,
    q_base_robot: np.ndarray,
    *,
    frame: str = "base",
) -> np.ndarray:
    """Target gripper orientation from a latched pen reference.

    On the pedal 0->1 edge the caller latches ``q0_pen`` (pen orientation then)
    and ``q_base_robot`` (robot orientation then). Each tick this maps the pen's
    motion since the latch into a FANUC-frame target:

        frame="base":  dR = R_now · R0⁻¹ ;  R_target = (C dR Cᵀ) · R_base
        frame="body":  dR = R0⁻¹ · R_now ;  R_target = R_base · (C dR Cᵀ)

    Returns a scalar-last unit quaternion. With ``q_now_pen == q0_pen`` the
    result equals ``q_base_robot`` for either frame (no motion -> no command).
    """
    q0 = quat_normalize(q0_pen)
    q_now = quat_normalize(q_now_pen)
    q_base = quat_normalize(q_base_robot)

    if frame == "base":
        dR_pen = quat_mul(q_now, quat_conj(q0))
        dR_fanuc = fanuc_from_pen_quat(dR_pen)
        return quat_normalize(quat_mul(dR_fanuc, q_base))
    if frame == "body":
        dR_pen = quat_mul(quat_conj(q0), q_now)
        dR_fanuc = fanuc_from_pen_quat(dR_pen)
        return quat_normalize(quat_mul(q_base, dR_fanuc))
    raise ValueError(f"frame must be 'base' or 'body', got {frame!r}")


# --------------------------------------------------------------------------- #
# FANUC RTOS command [3:6] convention (pinned empirically by teleop_orient_probe,
# residual < 0.11 deg over 16 poses incl. a combined pose; see udp_protocal.md).
#
# Forward: the base-frame orientation the RTOS actually reaches for command angles
#   [e0, e1, e2] (radians) is
#       R = Rx(-e2) @ Ry(-e1) @ Rz(-e0) = (Rz(e0) @ Ry(e1) @ Rx(e2))^T
# Baseline [0, 0, pi] -> Rx(pi) = gripper pointing straight down.
# --------------------------------------------------------------------------- #
def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def rotation_from_fanuc_euler(e0: float, e1: float, e2: float) -> np.ndarray:
    """Base-frame orientation the RTOS reaches for command [e0, e1, e2] (rad)."""
    return _Rx(-e2) @ _Ry(-e1) @ _Rz(-e0)


def fanuc_euler_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """Command [e0, e1, e2] (rad) needed to reach base-frame orientation R.

    Solves Rz(e0)Ry(e1)Rx(e2) = R^T via the standard ZYX (yaw-pitch-roll)
    decomposition. Near the pitch singularity (|e1| ~ 90 deg) e2 is set to 0 and
    the yaw absorbs the coupled term.
    """
    M = np.asarray(R, dtype=float).T
    m20 = min(1.0, max(-1.0, float(M[2, 0])))
    e1 = math.asin(-m20)
    if abs(m20) < 0.999999:
        e0 = math.atan2(M[1, 0], M[0, 0])
        e2 = math.atan2(M[2, 1], M[2, 2])
    else:  # gimbal lock
        e0 = math.atan2(-M[0, 1], M[1, 1])
        e2 = 0.0
    return e0, e1, e2


# --------------------------------------------------------------------------- #
# Small helpers used by tests / callers
# --------------------------------------------------------------------------- #
def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / float(np.linalg.norm(axis))
    h = 0.5 * float(angle_rad)
    return np.array([*(axis * np.sin(h)), np.cos(h)], dtype=float)


def quat_geodesic_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest rotation angle (deg) between two orientations."""
    a = quat_normalize(a)
    b = quat_normalize(b)
    d = abs(float(np.dot(a, b)))
    d = min(1.0, max(-1.0, d))
    return float(np.degrees(2.0 * np.arccos(d)))


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    TOL_DEG = 1e-4  # arccos-based geodesic angle amplifies fp noise near identity
    rng_angles = [0.0, 17.0, 45.0, 90.0, 123.0, 179.0, -88.0]
    axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0.3, -0.7, 0.6]]

    # 1) C is a proper rotation.
    assert np.allclose(C_PEN_TO_FANUC @ C_PEN_TO_FANUC.T, np.eye(3)), "C not orthogonal"
    assert np.isclose(np.linalg.det(C_PEN_TO_FANUC), 1.0), "det(C) != +1"

    # 2) quat <-> matrix round trip.
    for ax in axes:
        for a in rng_angles:
            q = quat_from_axis_angle(ax, np.radians(a))
            R = quat_to_matrix(q)
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9), "R not orthonormal"
            assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9), "det(R) != 1"
            q2 = matrix_to_quat(R)
            # q and -q are the same rotation
            assert quat_geodesic_angle_deg(q, q2) < TOL_DEG, "quat round-trip failed"

    # 3) basis change preserves rotation-ness and is consistent quat<->matrix.
    for ax in axes:
        q = quat_from_axis_angle(ax, np.radians(63.0))
        Rf = fanuc_from_pen_matrix(quat_to_matrix(q))
        assert np.allclose(Rf @ Rf.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(Rf), 1.0, atol=1e-9)
        qf = fanuc_from_pen_quat(q)
        assert quat_geodesic_angle_deg(matrix_to_quat(Rf), qf) < TOL_DEG

    # 4) axis mapping: a pen rotation about Win_Y(up) must become a FANUC
    #    rotation about FANUC_Z by the same angle (since C·Win_Y = FANUC_Z).
    for a in rng_angles:
        q_pen = quat_from_axis_angle([0, 1, 0], np.radians(a))         # about Win_Y
        q_expect = quat_from_axis_angle([0, 0, 1], np.radians(a))       # about FANUC_Z
        assert quat_geodesic_angle_deg(fanuc_from_pen_quat(q_pen), q_expect) < TOL_DEG, (
            f"axis remap wrong at {a} deg"
        )

    # 5) no motion -> no command, both frames.
    for frame in ("base", "body"):
        q0 = quat_from_axis_angle([0.2, 0.5, -0.3], np.radians(40.0))
        q_base = quat_from_axis_angle([1, 0, 0], np.radians(30.0))
        out = relative_target_quat(q0, q0, q_base, frame=frame)
        assert quat_geodesic_angle_deg(out, q_base) < TOL_DEG, f"{frame}: idle moved target"

    # 6) base-frame delta: pen turns about Win_Y by +d from a flat latch, robot
    #    base = identity -> target is a FANUC_Z rotation by +d.
    for d in (10.0, 35.0, 90.0):
        q0 = quat_from_axis_angle([0, 0, 1], 0.0)  # identity
        q_now = quat_from_axis_angle([0, 1, 0], np.radians(d))
        q_base = quat_from_axis_angle([0, 0, 1], 0.0)
        tgt = relative_target_quat(q0, q_now, q_base, frame="base")
        expect = quat_from_axis_angle([0, 0, 1], np.radians(d))
        assert quat_geodesic_angle_deg(tgt, expect) < TOL_DEG, f"base delta wrong at {d}"

    # 7) base-frame delta composes onto a non-identity robot base by pre-mult.
    d = 25.0
    q0 = quat_from_axis_angle([0, 0, 1], 0.0)
    q_now = quat_from_axis_angle([0, 1, 0], np.radians(d))          # about Win_Y
    q_base = quat_from_axis_angle([1, 0, 0], np.radians(50.0))      # arbitrary base
    tgt = relative_target_quat(q0, q_now, q_base, frame="base")
    expect = quat_mul(quat_from_axis_angle([0, 0, 1], np.radians(d)), q_base)
    assert quat_geodesic_angle_deg(tgt, expect) < TOL_DEG, "base-frame compose wrong"

    print("teleop_orientation self-test: ALL PASS")


if __name__ == "__main__":
    _selftest()
