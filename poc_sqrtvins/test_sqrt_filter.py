import unittest

import numpy as np

from poc_sqrtvins.sqrt_filter import SquareRootEKF


class SquareRootFilterTests(unittest.TestCase):
    def test_update_matches_linear_kf_covariance(self):
        dtype = np.float32
        x0 = np.array([0.4, -0.2, 0.1], dtype=dtype)
        p0 = np.diag([0.7, 0.5, 0.3]).astype(dtype)
        H = np.array([[1.0, 0.3, -0.2], [0.0, 1.0, 0.4]], dtype=dtype)
        R = np.diag([0.08, 0.12]).astype(dtype)
        z = np.array([0.9, -0.1], dtype=dtype)
        expected_s = H @ p0 @ H.T + R
        expected_k = p0 @ H.T @ np.linalg.inv(expected_s)
        expected_x = x0 + expected_k @ (z - H @ x0)
        expected_p = p0 - expected_k @ expected_s @ expected_k.T

        f = SquareRootEKF(x0, p0, dtype=dtype)
        f.update(z, H, R, robust=False)
        np.testing.assert_allclose(f.x, expected_x, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(f.covariance(), expected_p, rtol=2e-4, atol=2e-4)

    def test_predict_and_update_remain_positive_definite(self):
        f = SquareRootEKF(np.zeros(4, dtype=np.float32), np.eye(4, dtype=np.float32))
        F = np.eye(4, dtype=np.float32)
        F[0, 1] = 0.1
        for _ in range(100):
            f.predict(F, np.full(4, 1e-4, dtype=np.float32))
            f.update(np.array([0.2], dtype=np.float32), np.array([[1, 0, 0, 0]], dtype=np.float32), np.array([[0.01]], dtype=np.float32), robust=True)
        eigenvalues = np.linalg.eigvalsh(f.covariance().astype(np.float64))
        self.assertGreater(float(np.min(eigenvalues)), 0.0)

    def test_outlier_is_downweighted(self):
        f = SquareRootEKF(np.zeros(2, dtype=np.float32), np.eye(2, dtype=np.float32))
        stats = f.update(np.array([20.0], dtype=np.float32), np.array([[1, 0]], dtype=np.float32), np.array([[0.01]], dtype=np.float32), robust=True, huber_k=2.5, hard_gate=8.0)
        self.assertLess(stats.weight, 1.0)
        self.assertLess(abs(float(f.x[0])), 2.0)


if __name__ == "__main__":
    unittest.main()
