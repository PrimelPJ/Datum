"""Synthetic world for replay without a vehicle.

Generates a landmark field (the "HD map"), writes it out as tiles,
and simulates a vehicle driving through it: at each step it produces
noisy odometry, the landmarks visible from the true pose, and a few
fake dynamic objects whose points should be masked away.

This is what the demo script and the integration test drive. The same
tile files it writes are what the S3 uploader in cloud/tile_ingest
ships to AWS, so the local and cloud paths share one format.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .tiles import MapTile, tile_key


def build_world(rng: np.random.Generator, extent_m: float = 400.0, n_landmarks: int = 600):
    """Random static landmark field over a square region."""
    return rng.uniform(-extent_m / 2, extent_m / 2, size=(n_landmarks, 2))


def write_tiles(landmarks: np.ndarray, out_dir: str | Path) -> int:
    """Bucket landmarks into tiles and write <key>.json files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[list[float]]] = {}
    for point in landmarks:
        buckets.setdefault(tile_key(point[0], point[1]), []).append([float(point[0]), float(point[1])])
    for key, pts in buckets.items():
        (out / f"{key}.json").write_text(MapTile(key=key, landmarks=pts).to_json())
    return len(buckets)


def visible_landmarks(landmarks: np.ndarray, pose, range_m: float = 45.0) -> np.ndarray:
    """Landmarks within sensor range, expressed in the vehicle frame."""
    x, y, yaw = pose
    rel = landmarks - np.array([x, y])
    dist = np.linalg.norm(rel, axis=1)
    near = rel[dist < range_m]
    c, s = math.cos(-yaw), math.sin(-yaw)
    r = np.array([[c, -s], [s, c]])
    return (r @ near.T).T


def drive(n_steps: int = 120, speed_mps: float = 2.0, seed: int = 7):
    """Yield (true_pose, noisy_odom_increment, vehicle_frame_observations).

    The vehicle drives a loop; odometry noise accumulates the way it
    does on a real platform, which is exactly the drift the map match
    has to correct.
    """
    rng = np.random.default_rng(seed)
    landmarks = build_world(rng)
    pose = np.array([0.0, 0.0, 0.0])
    for step in range(n_steps):
        dyaw_true = 0.03 * math.sin(step / 15.0)
        dx_true = speed_mps
        pose[2] += dyaw_true
        pose[0] += math.cos(pose[2]) * dx_true
        pose[1] += math.sin(pose[2]) * dx_true

        odom = (
            dx_true + rng.normal(0, 0.06),
            rng.normal(0, 0.02),
            dyaw_true + rng.normal(0, 0.004),
        )
        obs = visible_landmarks(landmarks, pose)
        obs = obs + rng.normal(0, 0.08, size=obs.shape)  # sensor noise
        yield pose.copy(), odom, obs, landmarks
