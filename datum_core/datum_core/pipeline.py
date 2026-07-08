"""Frame-level localization pipeline.

One object that owns the whole per-frame flow, so the ROS node is a
thin shell (subscribe, call process_frame, publish) and the entire
pipeline is testable as plain Python:

    frame features + dynamic mask
        -> drop dynamic points          (masking)
        -> transform by prior pose
        -> register against map tiles   (matching)
        -> gate and fuse                (ekf)
        -> fused pose out
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ekf import PoseEKF
from .map_client import TileClient
from .masking import filter_features, mask_coverage
from .matching import icp_2d

MAX_DYNAMIC_COVERAGE = 0.55  # above this, skip the match and coast


@dataclass
class FrameResult:
    pose: np.ndarray
    matched: bool
    static_points: int
    dynamic_points: int
    rmse: float
    reason: str


class LocalizationPipeline:
    def __init__(self, tile_client: TileClient, ekf: PoseEKF | None = None):
        self.tiles = tile_client
        self.ekf = ekf or PoseEKF()

    def on_odometry(self, dx: float, dy: float, dyaw: float) -> None:
        self.ekf.predict(dx, dy, dyaw)

    def process_frame(self, ground_points: np.ndarray, dynamic_mask: np.ndarray | None,
                      pixel_points: np.ndarray | None = None) -> FrameResult:
        """Run one camera frame through the pipeline.

        ground_points: Nx2 observed static-candidate points in the
        vehicle frame, already projected to the ground plane. When a
        dynamic_mask and pixel_points (Nx2, image coordinates aligned
        with ground_points rows) are given, masked rows are dropped.
        """
        ground_points = np.asarray(ground_points, dtype=float).reshape(-1, 2)
        n_dynamic = 0

        if dynamic_mask is not None and pixel_points is not None:
            if mask_coverage(dynamic_mask) > MAX_DYNAMIC_COVERAGE:
                return FrameResult(self.ekf.pose, False, 0, len(ground_points),
                                   np.inf, "scene too dynamic, coasting on odometry")
            static_px, _ = filter_features(pixel_points, dynamic_mask)
            keep = np.ones(len(ground_points), dtype=bool)
            px = np.asarray(pixel_points, dtype=float).reshape(-1, 2)
            static_set = {tuple(p) for p in static_px}
            for i, p in enumerate(px):
                if tuple(p) not in static_set:
                    keep[i] = False
            n_dynamic = int((~keep).sum())
            ground_points = ground_points[keep]

        # Transform observations into map frame using the prior pose.
        x, y, yaw = self.ekf.pose
        c, s = np.cos(yaw), np.sin(yaw)
        r = np.array([[c, -s], [s, c]])
        in_map = (r @ ground_points.T).T + np.array([x, y])

        landmarks = self.tiles.landmarks_around(x, y, ring=1)
        if len(landmarks) < 3:
            return FrameResult(self.ekf.pose, False, len(ground_points), n_dynamic,
                               np.inf, "no map tiles for this area")

        match = icp_2d(in_map, np.array(landmarks))
        if not match.usable:
            return FrameResult(self.ekf.pose, False, len(ground_points), n_dynamic,
                               match.rmse, "match rejected by quality gate")

        # Compose the ICP correction with the prior to get a measured pose.
        mc, ms = np.cos(match.rotation), np.sin(match.rotation)
        mr = np.array([[mc, -ms], [ms, mc]])
        corrected_xy = mr @ np.array([x, y]) + match.translation
        measured = (corrected_xy[0], corrected_xy[1], yaw + match.rotation)

        applied = self.ekf.update_map_match(measured)
        reason = "fused" if applied else "match rejected by EKF gate"
        return FrameResult(self.ekf.pose, applied, len(ground_points), n_dynamic,
                           match.rmse, reason)
