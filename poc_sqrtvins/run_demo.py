"""Run the sqrtVINS-inspired synthetic 3D tracking POC.

Run from ``navigate_indoor``:

    py -m poc_sqrtvins.run_demo
    py -m poc_sqrtvins.run_demo --plot
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from poc_sqrtvins.sqrt_filter import SquareRootEKF
    from poc_sqrtvins.vins_model import (
        ATT, GRAVITY, POS, STATE_SIZE, camera_measurement, propagate_filter,
        rpy_matrix,
    )
else:
    from .sqrt_filter import SquareRootEKF
    from .vins_model import ATT, GRAVITY, POS, STATE_SIZE, camera_measurement, propagate_filter, rpy_matrix


def truth(t: float, dt: float = 1e-3) -> np.ndarray:
    """Smooth 3D trajectory used as ground truth."""
    p = np.array([
        0.45 * t + 0.20 * math.sin(0.55 * t),
        0.35 * math.sin(0.75 * t),
        1.00 + 0.10 * math.sin(0.45 * t),
    ], dtype=np.float32)
    rpy = np.array([
        0.06 * math.sin(0.65 * t),
        0.05 * math.cos(0.50 * t),
        0.25 * math.sin(0.38 * t),
    ], dtype=np.float32)
    vel = (truth_position(t + dt) - truth_position(t - dt)) / (2.0 * dt)
    acc = (truth_position(t + dt) - 2.0 * truth_position(t) + truth_position(t - dt)) / (dt * dt)
    rates = (truth_attitude(t + dt) - truth_attitude(t - dt)) / (2.0 * dt)
    return np.r_[p, vel, rpy, np.zeros(6, dtype=np.float32)]


def truth_position(t: float) -> np.ndarray:
    return np.array([0.45 * t + 0.20 * math.sin(0.55 * t), 0.35 * math.sin(0.75 * t), 1.00 + 0.10 * math.sin(0.45 * t)], dtype=np.float32)


def truth_attitude(t: float) -> np.ndarray:
    return np.array([0.06 * math.sin(0.65 * t), 0.05 * math.cos(0.50 * t), 0.25 * math.sin(0.38 * t)], dtype=np.float32)


def imu_truth(t: float, dt: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    state = truth(t, dt)
    acc = (truth_position(t + dt) - 2.0 * truth_position(t) + truth_position(t - dt)) / (dt * dt)
    rates = (truth_attitude(t + dt) - truth_attitude(t - dt)) / (2.0 * dt)
    return rpy_matrix(state[ATT]).T @ (acc - GRAVITY), rates


def run(robust: bool, seed: int = 7, duration: float = 12.0) -> dict:
    rng = np.random.default_rng(seed)
    imu_hz = 100
    dt = 1.0 / imu_hz
    camera_every = 10
    steps = int(duration * imu_hz)

    initial = truth(0.0)
    initial[[0, 1, 2]] += np.array([0.45, -0.30, 0.20], dtype=np.float32)
    initial[[3, 4, 5]] += np.array([0.10, -0.12, 0.08], dtype=np.float32)
    initial[ATT] += np.array([0.08, -0.06, 0.12], dtype=np.float32)
    covariance0 = np.diag(np.array([
        *([0.6] * 3), *([0.3] * 3), *([0.25] * 3), *([0.08] * 3), *([0.08] * 3)
    ], dtype=np.float32) ** 2)
    filt = SquareRootEKF(initial, covariance0)
    process_std = np.array([
        *([0.002] * 3), *([0.025] * 3), *([0.002] * 3), *([0.0008] * 3), *([0.0015] * 3)
    ], dtype=np.float32)
    cam_R = np.diag(np.array([0.035, 0.035, 0.045, 0.018, 0.018, 0.025], dtype=np.float32) ** 2)

    errors = []
    outliers = 0
    downweighted = 0
    innovations = []
    t0 = time.perf_counter()
    for k in range(steps):
        t = (k + 1) * dt
        accel, gyro = imu_truth(t)
        accel += rng.normal(0.0, 0.035, 3).astype(np.float32)
        gyro += rng.normal(0.0, 0.004, 3).astype(np.float32)
        propagate_filter(filt, accel, gyro, dt, process_std)

        if k % camera_every == 0:
            gt = truth(t)
            z, H = camera_measurement(gt)
            is_outlier = rng.random() < 0.10
            if is_outlier:
                z = z.copy()
                z[:3] += rng.normal(0.0, 1.5, 3).astype(np.float32)
                z[3:6] += rng.normal(0.0, 0.65, 3).astype(np.float32)
                outliers += 1
            z += rng.multivariate_normal(np.zeros(6), cam_R).astype(np.float32)
            stats = filt.update(z, H, cam_R, robust=robust)
            innovations.append(stats.mahalanobis)
            if stats.weight < 0.999:
                downweighted += 1

        gt = truth(t)
        pos_err = float(np.linalg.norm(filt.x[POS] - gt[POS]))
        att_err = float(np.linalg.norm(filt.x[ATT] - gt[ATT]))
        errors.append((pos_err, att_err))

    elapsed = time.perf_counter() - t0
    errors = np.asarray(errors)
    return {
        "robust": robust,
        "steps": steps,
        "camera_updates": math.ceil(steps / camera_every),
        "injected_outliers": outliers,
        "downweighted_updates": downweighted,
        "innovation_median": float(np.median(innovations)),
        "innovation_max": float(np.max(innovations)),
        "innovation_trace": innovations[:5],
        "position_rmse_m": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
        "attitude_rmse_deg": float(np.degrees(np.sqrt(np.mean(errors[:, 1] ** 2)))),
        "position_p95_m": float(np.percentile(errors[:, 0], 95)),
        "elapsed_ms": elapsed * 1000.0,
        "imu_rate_hz": steps / max(elapsed, 1e-9),
        "min_cov_eigenvalue": float(np.min(np.linalg.eigvalsh(filt.covariance().astype(np.float64)))),
        "trajectory": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="plot position error if matplotlib is available")
    args = parser.parse_args()

    results = [run(False), run(True)]
    print("sqrtVINS-inspired POC: 15-state 3D IMU + camera SRF")
    print("measurement outliers are injected at 10%; robust mode uses Huber R inflation")
    print()
    print(f"{'mode':<12}{'pos RMSE':>12}{'att RMSE':>13}{'pos P95':>12}{'downweighted':>15}{'time':>12}{'rate':>12}")
    for r in results:
        print(f"{('robust' if r['robust'] else 'plain'):<12}"
              f"{r['position_rmse_m']:>11.3f}m"
              f"{r['attitude_rmse_deg']:>12.2f}deg"
              f"{r['position_p95_m']:>11.3f}m"
              f"{r['downweighted_updates']:>15}"
              f"{r['elapsed_ms']:>10.1f}ms"
              f"{r['imu_rate_hz']:>10.0f}Hz")
    print(f"\npositive-definite check (robust final P): {results[1]['min_cov_eigenvalue']:.3e}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            plt.plot(results[0]["trajectory"][:, 0], label="plain")
            plt.plot(results[1]["trajectory"][:, 0], label="robust")
            plt.xlabel("IMU sample")
            plt.ylabel("position error (m)")
            plt.legend()
            plt.tight_layout()
            plt.show()
        except ImportError:
            print("matplotlib is not installed; skipping plot")


if __name__ == "__main__":
    main()
