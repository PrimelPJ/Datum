"""Run the full Datum pipeline on a simulated drive. No ROS needed.

    python demo.py

Simulates a vehicle driving 240 m through a landmark field with noisy
odometry, writes the landmark field out as map tiles (same format the
S3 uploader ships), and compares three ways of estimating pose:

  1. dead reckoning: odometry only, no map
  2. Datum: masking + map matching + EKF fusion
  3. Datum with 30% dynamic clutter injected (masked away)
"""

import tempfile
from pathlib import Path

import numpy as np

from datum_core import LocalizationPipeline, LocalTileStore, PoseEKF, TileClient, boxes_to_mask
from datum_core.simworld import drive, write_tiles


def run(with_clutter: bool, tiles_root: Path):
    rng = np.random.default_rng(42)
    pipeline = None
    dead_reckon = np.array([0.0, 0.0, 0.0])
    err_fused, err_dr = [], []
    frames_fused = 0

    for true_pose, odom, obs, landmarks in drive():
        if pipeline is None:
            tile_dir = tiles_root / ("clutter" if with_clutter else "clean")
            n = write_tiles(landmarks, tile_dir)
            print(f"  wrote {n} map tiles to {tile_dir}")
            pipeline = LocalizationPipeline(TileClient(LocalTileStore(tile_dir)), PoseEKF())

        pipeline.on_odometry(*odom)
        c, s = np.cos(dead_reckon[2]), np.sin(dead_reckon[2])
        dead_reckon[:2] += [c * odom[0] - s * odom[1], s * odom[0] + c * odom[1]]
        dead_reckon[2] += odom[2]

        mask = pixel_points = None
        if with_clutter:
            n = len(obs)
            n_dyn = int(0.3 * n)
            clutter = rng.uniform(-5, 5, size=(n_dyn, 2)) + rng.uniform(-20, 20, size=(1, 2))
            obs = np.vstack([obs, clutter])
            pixel_points = np.zeros((len(obs), 2))
            pixel_points[:n] = [200, 200]
            pixel_points[n:] = [50, 50]
            mask = boxes_to_mask(np.array([[30, 30, 70, 70]]), 240, 320)

        result = pipeline.process_frame(obs, mask, pixel_points)
        frames_fused += int(result.matched)
        err_fused.append(np.linalg.norm(result.pose[:2] - true_pose[:2]))
        err_dr.append(np.linalg.norm(dead_reckon[:2] - true_pose[:2]))

    return np.mean(err_fused[20:]), np.max(err_fused[20:]), np.mean(err_dr[20:]), frames_fused


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tiles_root = Path(tmp)
        print("clean scene (no dynamic objects):")
        fused_mean, fused_max, dr_mean, n = run(False, tiles_root)
        print(f"  dead reckoning mean error : {dr_mean:6.2f} m")
        print(f"  Datum fused mean error    : {fused_mean:6.2f} m (max {fused_max:.2f} m, {n}/120 frames fused)")
        print()
        print("dynamic scene (30% clutter points, masked):")
        fused_mean, fused_max, dr_mean, n = run(True, tiles_root)
        print(f"  dead reckoning mean error : {dr_mean:6.2f} m")
        print(f"  Datum fused mean error    : {fused_mean:6.2f} m (max {fused_max:.2f} m, {n}/120 frames fused)")


if __name__ == "__main__":
    main()
