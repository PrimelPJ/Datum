"""End-to-end test: the claim Datum makes, verified.

Drive a simulated vehicle 120 steps. Dead reckoning alone drifts;
the full pipeline (mask, match, fuse) must track the true pose far
more tightly. Then repeat with dynamic clutter injected and confirm
masking keeps the match usable.
"""

import numpy as np

from datum_core import LocalizationPipeline, LocalTileStore, PoseEKF, TileClient, boxes_to_mask
from datum_core.simworld import drive, visible_landmarks, write_tiles


def _run(tmp_path, with_clutter: bool):
    rng = np.random.default_rng(42)
    pipeline = None
    dead_reckon = np.array([0.0, 0.0, 0.0])
    errors_fused = []
    errors_dr = []

    for true_pose, odom, obs, landmarks in drive():
        if pipeline is None:
            tiles_dir = tmp_path / ("tiles_clutter" if with_clutter else "tiles")
            write_tiles(landmarks, tiles_dir)
            pipeline = LocalizationPipeline(
                TileClient(LocalTileStore(tiles_dir)),
                PoseEKF(initial_pose=(0.0, 0.0, 0.0)),
            )

        pipeline.on_odometry(*odom)
        c, s = np.cos(dead_reckon[2]), np.sin(dead_reckon[2])
        dead_reckon[0] += c * odom[0] - s * odom[1]
        dead_reckon[1] += s * odom[0] + c * odom[1]
        dead_reckon[2] += odom[2]

        pixel_points = None
        mask = None
        if with_clutter:
            # Pretend 30% of observed points came from moving objects:
            # give them pixel coordinates inside a detection box, the
            # rest outside it.
            n = len(obs)
            n_dyn = int(0.3 * n)
            clutter = rng.uniform(-5, 5, size=(n_dyn, 2)) + rng.uniform(-20, 20, size=(1, 2))
            obs = np.vstack([obs, clutter])
            pixel_points = np.zeros((len(obs), 2))
            pixel_points[:n] = [200, 200]          # static region
            pixel_points[n:] = [50, 50]            # inside dynamic box
            mask = boxes_to_mask(np.array([[30, 30, 70, 70]]), 240, 320)

        result = pipeline.process_frame(obs, mask, pixel_points)
        errors_fused.append(np.linalg.norm(result.pose[:2] - true_pose[:2]))
        errors_dr.append(np.linalg.norm(dead_reckon[:2] - true_pose[:2]))

    return float(np.mean(errors_fused[20:])), float(np.mean(errors_dr[20:]))


def test_fusion_beats_dead_reckoning(tmp_path):
    fused, dr = _run(tmp_path, with_clutter=False)
    assert fused < 1.0, f"fused error {fused:.2f} m too large"
    assert fused < dr / 2, f"fusion ({fused:.2f} m) should beat dead reckoning ({dr:.2f} m)"


def test_masking_survives_dynamic_clutter(tmp_path):
    fused, dr = _run(tmp_path, with_clutter=True)
    assert fused < 1.5, f"fused error with clutter {fused:.2f} m too large"
    assert fused < dr / 2
