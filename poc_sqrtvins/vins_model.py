"""Minimal 15-state visual-inertial model for the sqrtVINS POC.

State layout: ``position(3), velocity(3), roll-pitch-yaw(3), gyro_bias(3),
accelerometer_bias(3)``.  This is deliberately small and uses Euler angles;
the production paper uses manifold states/quaternions and a complete MSCKF
front-end.  The purpose here is to exercise the square-root filter with the
same IMU/camera fusion pattern.
"""

from __future__ import annotations

import math

import numpy as np

from .sqrt_filter import SquareRootEKF


POS = slice(0, 3)
VEL = slice(3, 6)
ATT = slice(6, 9)
GB = slice(9, 12)
AB = slice(12, 15)
STATE_SIZE = 15
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float32)


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float32)


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    """Body-to-world rotation for XYZ roll/pitch/yaw angles."""
    roll, pitch, yaw = [float(v) for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def wrap_angles(angles: np.ndarray) -> np.ndarray:
    return (np.asarray(angles) + math.pi) % (2.0 * math.pi) - math.pi


def propagate_nominal(x: np.ndarray, accel_body: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
    """One first-order IMU nominal-state propagation."""
    x = np.asarray(x, dtype=np.float32).copy()
    accel_body = np.asarray(accel_body, dtype=np.float32)
    gyro = np.asarray(gyro, dtype=np.float32)
    R = rpy_matrix(x[ATT])
    unbiased_accel = accel_body - x[AB]
    accel_world = R @ unbiased_accel + GRAVITY
    x[POS] += x[VEL] * dt + 0.5 * accel_world * (dt * dt)
    x[VEL] += accel_world * dt
    x[ATT] = wrap_angles(x[ATT] + (gyro - x[GB]) * dt)
    return x


def imu_jacobian(x: np.ndarray, accel_body: np.ndarray, dt: float) -> np.ndarray:
    """First-order error-state Jacobian for the compact demo model."""
    F = np.eye(STATE_SIZE, dtype=np.float32)
    R = rpy_matrix(x[ATT])
    accel_body = np.asarray(accel_body, dtype=np.float32)
    F[POS, VEL] = np.eye(3, dtype=np.float32) * dt
    F[VEL, ATT] = -R @ skew(accel_body - x[AB]) * dt
    F[POS, ATT] = -0.5 * R @ skew(accel_body - x[AB]) * (dt * dt)
    F[VEL, AB] = -R * dt
    F[POS, AB] = -0.5 * R * (dt * dt)
    F[ATT, GB] = -np.eye(3, dtype=np.float32) * dt
    return F


def propagate_filter(
    filt: SquareRootEKF,
    accel_body: np.ndarray,
    gyro: np.ndarray,
    dt: float,
    process_std: np.ndarray,
) -> None:
    F = imu_jacobian(filt.x, accel_body, dt)
    filt.x = propagate_nominal(filt.x, accel_body, gyro, dt)
    filt.predict(F, process_std)


def camera_measurement(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute camera pose proxy: position + orientation in the world frame."""
    H = np.zeros((6, STATE_SIZE), dtype=np.float32)
    H[0:3, POS] = np.eye(3, dtype=np.float32)
    H[3:6, ATT] = np.eye(3, dtype=np.float32)
    return H @ x, H

