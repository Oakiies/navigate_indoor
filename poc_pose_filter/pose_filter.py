"""POC: pose outlier rejection + smoothing.

The raw per-frame localization is mostly good (median heading jump ~1.8 deg) but
~6% of frames jump wildly (>25 deg heading / teleport) — those outliers are what
make the AR ribbon jerk / the projection explode. This filter predicts the pose
from recent motion, REJECTS frames that jump too far UNLESS strongly supported
(high inliers), holds through short outlier bursts, and smooths accepted fixes.

Standalone — does not touch core/ or services/.
"""
import math


def _blend_heading(prev, target, alpha):
    d = ((target - prev + 180.0) % 360.0) - 180.0
    return (prev + alpha * d) % 360.0


class PoseFilter:
    def __init__(self, pos_gate=80.0, head_gate=25.0, strong_inliers=45,
                 pos_alpha=0.45, head_alpha=0.5, max_reject=3):
        self.pos_gate = pos_gate
        self.head_gate = head_gate
        self.strong_inliers = strong_inliers
        self.pos_alpha = pos_alpha
        self.head_alpha = head_alpha
        self.max_reject = max_reject
        self.reset()

    def reset(self):
        self.x = self.y = self.h = None
        self.vx = self.vy = 0.0
        self.reject_streak = 0
        self.n_reject = 0
        self.n_accept = 0

    def update(self, rx, ry, rtheta, inliers, dt=1.0):
        """Return (x, y, heading, accepted)."""
        if self.x is None:                       # first fix → accept
            self.x, self.y, self.h = rx, ry, rtheta
            self.n_accept += 1
            return self.x, self.y, self.h, True

        # predict from recent motion
        px, py = self.x + self.vx * dt, self.y + self.vy * dt
        dpos = math.hypot(rx - px, ry - py)
        dhead = abs(((rtheta - self.h + 180.0) % 360.0) - 180.0)
        strong = inliers >= self.strong_inliers
        outlier = (not strong) and (dpos > self.pos_gate or dhead > self.head_gate)

        if outlier and self.reject_streak < self.max_reject:
            # hold last accepted pose (coast position gently, freeze heading)
            self.reject_streak += 1
            self.n_reject += 1
            self.x, self.y = px, py
            self.vx *= 0.6
            self.vy *= 0.6
            return self.x, self.y, self.h, False

        # accept (also re-acquires after a long reject burst)
        self.reject_streak = 0
        self.n_accept += 1
        nx = self.x + (rx - self.x) * self.pos_alpha
        ny = self.y + (ry - self.y) * self.pos_alpha
        nh = _blend_heading(self.h, rtheta, self.head_alpha)
        self.vx = 0.5 * (nx - self.x) / dt + 0.5 * self.vx
        self.vy = 0.5 * (ny - self.y) / dt + 0.5 * self.vy
        self.x, self.y, self.h = nx, ny, nh
        return self.x, self.y, self.h, True
