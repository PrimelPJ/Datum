"""Extended Kalman filter for 2D pose fusion.

State: [x, y, yaw] in map frame. Predict step integrates body-frame
odometry (from wheel odom or IMU dead reckoning); update step fuses
the absolute map-relative pose produced by the map matcher.

This is the piece that makes cheap sensors viable: odometry alone
drifts without bound, and map matching alone is jumpy and sometimes
unavailable (heavy occlusion, missing tiles). Fused, the odometry
carries the vehicle between good matches and the matches pin down the
accumulated drift.
"""

from __future__ import annotations

import numpy as np


def wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


class PoseEKF:
    def __init__(
        self,
        initial_pose=(0.0, 0.0, 0.0),
        initial_cov_diag=(1.0, 1.0, 0.5),
        odom_noise_diag=(0.02, 0.02, 0.01),
        match_noise_diag=(0.15, 0.15, 0.03),
    ):
        self.x = np.array(initial_pose, dtype=float)
        self.p = np.diag(initial_cov_diag).astype(float)
        self.q = np.diag(odom_noise_diag).astype(float)
        self.r = np.diag(match_noise_diag).astype(float)
        self.updates_applied = 0
        self.updates_rejected = 0

    def predict(self, dx_body: float, dy_body: float, dyaw: float) -> None:
        """Integrate a body-frame odometry increment."""
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        self.x[0] += c * dx_body - s * dy_body
        self.x[1] += s * dx_body + c * dy_body
        self.x[2] = wrap_angle(self.x[2] + dyaw)

        # Jacobian of the motion model wrt state.
        f = np.array(
            [
                [1.0, 0.0, -s * dx_body - c * dy_body],
                [0.0, 1.0, c * dx_body - s * dy_body],
                [0.0, 0.0, 1.0],
            ]
        )
        self.p = f @ self.p @ f.T + self.q

    def update_map_match(self, measured_pose, gate_chi2: float = 7.81) -> bool:
        """Fuse an absolute pose measurement. Returns True if applied.

        A chi-square gate (3 dof, 95% at 7.81) rejects matches that
        disagree wildly with the filter, which is what protects the
        pose from a bad association in a repetitive scene.
        """
        z = np.array(measured_pose, dtype=float)
        innovation = z - self.x
        innovation[2] = wrap_angle(innovation[2])

        s = self.p + self.r
        try:
            s_inv = np.linalg.inv(s)
        except np.linalg.LinAlgError:
            return False
        mahalanobis2 = float(innovation @ s_inv @ innovation)
        if mahalanobis2 > gate_chi2:
            self.updates_rejected += 1
            return False

        k = self.p @ s_inv
        self.x = self.x + k @ innovation
        self.x[2] = wrap_angle(self.x[2])
        self.p = (np.eye(3) - k) @ self.p
        self.updates_applied += 1
        return True

    @property
    def pose(self) -> np.ndarray:
        return self.x.copy()

    @property
    def position_sigma(self) -> float:
        """1-sigma position uncertainty, meters (larger axis)."""
        return float(np.sqrt(max(self.p[0, 0], self.p[1, 1])))
