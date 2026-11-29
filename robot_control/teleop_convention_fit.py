#!/usr/bin/env python3
"""Reverse-engineer the RTOS command Euler convention from experiment data.

The Ubuntu->RTOS command carries a 3-angle orientation block at ``[3:6]`` whose
convention (axis order, intrinsic vs extrinsic, frame offset) is undocumented.
The RTOS->Ubuntu reply carries a 9-double block at ``[3:12]`` that is (very
likely) the measured 3x3 rotation matrix. By commanding several known Euler
triples and reading the measured matrix back, we can fit which convention the
RTOS uses -- no access to the RTOS source needed.

Given samples ``(commanded_euler, measured_R)`` this tries all 24 Euler
conventions (12 axis orders x intrinsic/extrinsic) plus a single best-fit
constant frame offset ``O`` (so ``measured_R ~= O @ R_euler(conv, e)``), and
reports the convention with the smallest residual.

Pure / offline -- depends only on numpy and teleop_orientation.
"""
from __future__ import annotations

import numpy as np

from teleop_orientation import quat_geodesic_angle_deg, matrix_to_quat

_AXIS = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}

# 6 Tait-Bryan + 6 proper-Euler axis orders.
EULER_ORDERS = [
    "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX",
    "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ",
]


def axis_matrix(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis == "Z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError(axis)


def euler_to_matrix(order: str, angles, *, intrinsic: bool) -> np.ndarray:
    a1, a2, a3 = (float(v) for v in angles)
    R1 = axis_matrix(order[0], a1)
    R2 = axis_matrix(order[1], a2)
    R3 = axis_matrix(order[2], a3)
    # intrinsic (body axes, order 1->2->3): R1 @ R2 @ R3
    # extrinsic (fixed axes, order 1->2->3): R3 @ R2 @ R1
    return R1 @ R2 @ R3 if intrinsic else R3 @ R2 @ R1


def project_to_so3(A: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix to A (orthogonal Procrustes via SVD)."""
    U, _S, Vt = np.linalg.svd(A)
    R = U @ Vt
    if np.linalg.det(R) < 0:  # reflect -> rotation
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return quat_geodesic_angle_deg(matrix_to_quat(Ra), matrix_to_quat(Rb))


def fit_convention(samples: list[tuple[tuple[float, float, float], np.ndarray]]) -> list[dict]:
    """Rank Euler conventions by residual against (commanded_euler, measured_R).

    Returns a list of dicts sorted best-first, each with keys: order, intrinsic,
    offset (O), residual_deg (mean), max_residual_deg.
    """
    results = []
    for order in EULER_ORDERS:
        for intrinsic in (True, False):
            preds = [euler_to_matrix(order, e, intrinsic=intrinsic) for e, _ in samples]
            meas = [R for _, R in samples]
            # Best constant left offset O minimizing sum ||O Rpred - Rmeas||:
            #   O = project_to_SO3( sum_i Rmeas_i Rpred_i^T )
            A = sum(Rm @ Rp.T for Rp, Rm in zip(preds, meas))
            O = project_to_so3(A)
            res = [_geodesic_deg(O @ Rp, Rm) for Rp, Rm in zip(preds, meas)]
            results.append(
                {
                    "order": order,
                    "intrinsic": intrinsic,
                    "offset": O,
                    "residual_deg": float(np.mean(res)),
                    "max_residual_deg": float(np.max(res)),
                }
            )
    results.sort(key=lambda r: r["residual_deg"])
    return results


def format_report(results: list[dict], top: int = 5) -> str:
    lines = ["convention fit (best first):"]
    for r in results[:top]:
        kind = "intrinsic" if r["intrinsic"] else "extrinsic"
        lines.append(
            f"  {r['order']} {kind:9s}  mean={r['residual_deg']:7.3f} deg  "
            f"max={r['max_residual_deg']:7.3f} deg"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Self-test: synthesize data with a KNOWN convention+offset, recover it.
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    rng = np.array  # no Math.random allowed; use a fixed varied sample set
    true_order, true_intrinsic = "ZYX", True
    # Arbitrary but fixed frame offset (a real rotation).
    O_true = euler_to_matrix("XYZ", (0.3, -0.2, 1.1), intrinsic=True)

    # Commanded triples: include the baseline [yaw,0,pi] and varied perturbations
    # of all three slots so conventions are distinguishable.
    cmds = [
        (0.0, 0.0, np.pi),
        (0.3, 0.0, np.pi),
        (-0.4, 0.0, np.pi),
        (0.0, 0.15, np.pi),
        (0.0, -0.2, np.pi),
        (0.0, 0.0, np.pi + 0.2),
        (0.0, 0.0, np.pi - 0.25),
        (0.2, 0.15, np.pi + 0.1),
        (-0.3, -0.1, np.pi - 0.15),
    ]
    samples = [
        (e, O_true @ euler_to_matrix(true_order, e, intrinsic=true_intrinsic))
        for e in cmds
    ]

    results = fit_convention(samples)
    best = results[0]
    assert best["order"] == true_order and best["intrinsic"] == true_intrinsic, (
        f"recovered {best['order']} intrinsic={best['intrinsic']}, "
        f"expected {true_order} intrinsic={true_intrinsic}\n" + format_report(results)
    )
    assert best["residual_deg"] < 1e-3, f"residual too high: {best['residual_deg']}"
    # recovered offset matches
    assert _geodesic_deg(best["offset"], O_true) < 1e-3, "offset mismatch"
    # the runner-up must be clearly worse (data is discriminative)
    assert results[1]["residual_deg"] > 0.5, "convention not uniquely identified"

    print("teleop_convention_fit self-test: ALL PASS")
    print(format_report(results, top=3))


if __name__ == "__main__":
    _selftest()
