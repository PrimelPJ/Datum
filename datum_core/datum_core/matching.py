"""Map matching: register observed static points against map landmarks.

Given the static feature points (already projected into the vehicle
frame on the ground plane) and the landmark points from the local map
tiles, estimate the rigid 2D transform (rotation + translation) that
best aligns observation to map. That transform, composed with the
prior pose, is the map-relative pose measurement fed to the EKF.

Method: iterative closest point with a closed-form SVD solve per
iteration (2D Umeyama, no scale). Deliberately simple and dependency
free; the point is a correct, testable reference implementation. Swap
in a robust matcher (point-to-line ICP, NDT) behind the same interface
for production.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MatchResult:
    rotation: float          # radians, observation -> map correction
    translation: np.ndarray  # [dx, dy] meters
    rmse: float              # post-alignment residual
    inliers: int             # associations under the gate
    converged: bool

    @property
    def usable(self) -> bool:
        """Gate used by the EKF: enough inliers and a sane residual."""
        return self.converged and self.inliers >= 6 and self.rmse < 0.75


def _best_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    """Closed-form least-squares rigid transform src -> dst (2D)."""
    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)
    h = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, d]) @ u.T
    theta = float(np.arctan2(r[1, 0], r[0, 0]))
    t = dst.mean(axis=0) - r @ src.mean(axis=0)
    return theta, t


def icp_2d(
    observed: np.ndarray,
    landmarks: np.ndarray,
    max_iterations: int = 20,
    association_gate_m: float = 3.0,
    tolerance: float = 1e-4,
) -> MatchResult:
    """Align observed points to landmarks. Both are Nx2, map frame meters.

    observed should already be transformed by the prior pose estimate,
    so the solved transform is a small correction on top of the prior.
    """
    observed = np.asarray(observed, dtype=float).reshape(-1, 2)
    landmarks = np.asarray(landmarks, dtype=float).reshape(-1, 2)
    if len(observed) < 3 or len(landmarks) < 3:
        return MatchResult(0.0, np.zeros(2), np.inf, 0, False)

    current = observed.copy()
    total_theta = 0.0
    total_t = np.zeros(2)
    prev_rmse = np.inf
    rmse = np.inf
    inliers = 0

    for _ in range(max_iterations):
        # Nearest-neighbor association with a distance gate.
        d2 = ((current[:, None, :] - landmarks[None, :, :]) ** 2).sum(axis=2)
        nn = d2.argmin(axis=1)
        nn_dist = np.sqrt(d2[np.arange(len(current)), nn])
        keep = nn_dist < association_gate_m
        inliers = int(keep.sum())
        if inliers < 3:
            return MatchResult(total_theta, total_t, np.inf, inliers, False)

        theta, t = _best_rigid(current[keep], landmarks[nn[keep]])
        c, s = np.cos(theta), np.sin(theta)
        r = np.array([[c, -s], [s, c]])
        current = (r @ current.T).T + t
        total_theta += theta
        total_t = r @ total_t + t

        rmse = float(np.sqrt((((current[keep] - landmarks[nn[keep]]) ** 2).sum(axis=1)).mean()))
        if abs(prev_rmse - rmse) < tolerance:
            break
        prev_rmse = rmse

    return MatchResult(total_theta, total_t, rmse, inliers, True)
