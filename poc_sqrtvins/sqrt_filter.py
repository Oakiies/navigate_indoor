"""Numerically stable square-root covariance EKF primitives.

The paper's implementation is a full C++ VINS.  This POC keeps the same
important idea: store the upper-triangular factor ``U`` where ``P = U.T @ U``
and never update covariance by subtracting ``KSK.T``.

Propagation and update both use QR/LLT-style factor operations.  The update
uses the joint covariance factorisation:

    [R + HPH.T, HP]       [sqrt(R), H L] [sqrt(R), H L].T
    [PH.T,       P ]  =   [0,        L  ] [0,        L  ].T

where ``L = U.T``.  The lower-right block of the Cholesky factor is the
posterior square-root covariance.  This avoids the numerically fragile
covariance subtraction used by a conventional EKF update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _positive_qr(matrix: np.ndarray) -> np.ndarray:
    """Return an upper triangular factor with positive diagonal."""
    _, r = np.linalg.qr(matrix, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    r = signs[:, None] * r
    return np.triu(r)


def _llt(matrix: np.ndarray, jitter: float = 1e-9) -> np.ndarray:
    """Cholesky factor with a tiny retry for nearly-singular float32 inputs."""
    matrix = 0.5 * (matrix + matrix.T)
    eye = np.eye(matrix.shape[0], dtype=matrix.dtype)
    scale = max(float(np.max(np.abs(np.diag(matrix)))), 1.0)
    for multiplier in (0.0, 1.0, 10.0, 100.0, 1000.0):
        try:
            return np.linalg.cholesky(matrix + eye * (jitter * scale * multiplier))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("LLT failed: covariance is not positive definite")


@dataclass
class UpdateStats:
    mahalanobis: float
    weight: float
    accepted: bool


class SquareRootEKF:
    """Small square-root covariance EKF suitable for the POC state model."""

    def __init__(self, x0: np.ndarray, covariance0: np.ndarray, dtype=np.float32):
        self.dtype = dtype
        self.x = np.asarray(x0, dtype=dtype).reshape(-1).copy()
        covariance0 = np.asarray(covariance0, dtype=dtype)
        self.U = _llt(covariance0).T.astype(dtype, copy=False)
        self.last_update = UpdateStats(0.0, 1.0, True)

    @property
    def dim(self) -> int:
        return self.x.size

    def covariance(self) -> np.ndarray:
        """Materialise P for diagnostics or a small measurement solve."""
        lower = self.U.T
        return lower @ lower.T

    def predict(self, F: np.ndarray, process_std: np.ndarray) -> None:
        """Propagate ``P`` using a square-root QR operation."""
        F = np.asarray(F, dtype=self.dtype)
        process_std = np.asarray(process_std, dtype=self.dtype).reshape(-1)
        if process_std.size != self.dim:
            raise ValueError("process_std must have one value per state dimension")

        # P+ = F U.T U F.T + Q, represented as A A.T.
        A = np.hstack((F @ self.U.T, np.diag(process_std)))
        self.U = _positive_qr(A.T).T.astype(self.dtype, copy=False)

    def update(
        self,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        h_x: Optional[np.ndarray] = None,
        robust: bool = True,
        huber_k: float = 5.0,
        hard_gate: float = 30.0,
    ) -> UpdateStats:
        """Apply a (locally) linear measurement with Huber-style robustness.

        ``h_x`` is the predicted measurement.  For linear measurements it can
        be omitted and ``H @ self.x`` is used.
        """
        z = np.asarray(z, dtype=self.dtype).reshape(-1)
        H = np.asarray(H, dtype=self.dtype)
        R = np.asarray(R, dtype=self.dtype)
        if h_x is None:
            h_x = H @ self.x
        residual = z - np.asarray(h_x, dtype=self.dtype).reshape(-1)

        P = self.covariance()
        S = H @ P @ H.T + R
        S_chol = _llt(S)
        whitened = np.linalg.solve(S_chol, residual)
        maha = float(np.linalg.norm(whitened))

        weight = 1.0
        if robust and maha > huber_k:
            weight = max(0.05, huber_k / max(maha, 1e-6))
        if robust and maha > hard_gate:
            # A very large innovation is almost certainly a bad visual pose
            # in this POC.  Keep a tiny amount of influence for re-acquisition
            # instead of hard-resetting the filter state.
            weight = min(weight, 0.02)

        # Inflate R rather than scaling the residual.  This keeps the update
        # covariance consistent with the amount of trust assigned to z.
        R_eff = R / (weight * weight)
        S_eff = H @ P @ H.T + R_eff
        S_eff_chol = _llt(S_eff)
        # K r = P H.T S^-1 r, solved without forming an inverse.
        solved = np.linalg.solve(S_eff_chol, residual)
        solved = np.linalg.solve(S_eff_chol.T, solved)
        self.x = self.x + (P @ H.T @ solved).astype(self.dtype, copy=False)

        # Joint covariance factor.  The posterior factor is the trailing
        # block; no P - KSK.T subtraction occurs here.
        L = self.U.T
        sqrt_R = _llt(R_eff)
        m = z.size
        top = np.hstack((sqrt_R, H @ L))
        bottom = np.hstack((np.zeros((self.dim, m), dtype=self.dtype), L))
        joint = np.vstack((top, bottom))
        joint_upper = _positive_qr(joint.T)
        joint_lower = joint_upper.T
        posterior_lower = joint_lower[m:, m:]
        self.U = np.triu(posterior_lower.T).astype(self.dtype, copy=False)

        self.last_update = UpdateStats(
            mahalanobis=maha,
            weight=float(weight),
            accepted=weight >= 0.999,
        )
        return self.last_update
