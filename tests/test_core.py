import numpy as np
import pytest

from datum_core import (
    LocalTileStore,
    MapTile,
    PoseEKF,
    TileClient,
    boxes_to_mask,
    filter_features,
    icp_2d,
    mask_coverage,
    neighbor_keys,
    tile_key,
)


class TestTiles:
    def test_key_is_stable_and_floors(self):
        assert tile_key(0.0, 0.0) == "t_0_0"
        assert tile_key(-0.1, 0.0) == "t_-1_0"
        assert tile_key(150.0, 250.0) == "t_1_2"

    def test_neighbor_ring_counts(self):
        assert len(neighbor_keys(0, 0, ring=1)) == 9
        assert len(neighbor_keys(0, 0, ring=2)) == 25
        assert tile_key(0, 0) in neighbor_keys(0, 0)

    def test_tile_json_round_trip(self):
        tile = MapTile(key="t_0_0", landmarks=[[1.0, 2.0], [3.5, -4.0]], version=3)
        restored = MapTile.from_json(tile.to_json())
        assert restored.key == tile.key
        assert restored.version == 3
        assert restored.landmarks == tile.landmarks


class TestTileClient:
    def test_local_store_and_lru(self, tmp_path):
        (tmp_path / "t_0_0.json").write_text(MapTile("t_0_0", [[1, 1]]).to_json())
        client = TileClient(LocalTileStore(tmp_path), cache_size=2)
        assert client.get("t_0_0") is not None
        assert client.get("t_0_0") is not None
        assert client.hits == 1 and client.misses == 1
        assert client.get("t_9_9") is None

    def test_landmarks_around_merges_tiles(self, tmp_path):
        (tmp_path / "t_0_0.json").write_text(MapTile("t_0_0", [[10, 10]]).to_json())
        (tmp_path / "t_1_0.json").write_text(MapTile("t_1_0", [[110, 10]]).to_json())
        client = TileClient(LocalTileStore(tmp_path))
        points = client.landmarks_around(50, 50, ring=1)
        assert [10, 10] in points and [110, 10] in points


class TestMasking:
    def test_boxes_rasterize_with_dilation(self):
        mask = boxes_to_mask(np.array([[10, 10, 20, 20]]), 40, 40, dilation_px=2)
        assert mask[15, 15]
        assert mask[9, 9]        # inside dilation
        assert not mask[30, 30]  # far away stays static

    def test_filter_splits_static_and_dynamic(self):
        mask = boxes_to_mask(np.array([[0, 0, 10, 10]]), 20, 20, dilation_px=0)
        pts = np.array([[5, 5], [15, 15], [-3, 4]])
        static, dynamic = filter_features(pts, mask)
        assert len(dynamic) == 1 and (dynamic[0] == [5, 5]).all()
        assert len(static) == 2  # out-of-bounds point counts as static

    def test_coverage_health_signal(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[:5, :] = True
        assert mask_coverage(mask) == pytest.approx(0.5)


class TestMatching:
    def test_recovers_known_offset(self):
        rng = np.random.default_rng(1)
        landmarks = rng.uniform(-30, 30, size=(60, 2))
        theta = 0.05
        c, s = np.cos(theta), np.sin(theta)
        observed = (np.array([[c, -s], [s, c]]) @ landmarks.T).T + [1.2, -0.8]
        # Solve for the correction that maps observed back onto landmarks.
        result = icp_2d(observed, landmarks)
        assert result.usable
        assert result.rotation == pytest.approx(-theta, abs=0.01)
        assert result.rmse < 0.05

    def test_degenerate_input_flagged(self):
        result = icp_2d(np.zeros((2, 2)), np.zeros((10, 2)))
        assert not result.usable


class TestEKF:
    def test_odometry_grows_uncertainty(self):
        ekf = PoseEKF()
        s0 = ekf.position_sigma
        for _ in range(50):
            ekf.predict(1.0, 0.0, 0.0)
        assert ekf.position_sigma > s0

    def test_map_match_shrinks_uncertainty(self):
        ekf = PoseEKF()
        for _ in range(20):
            ekf.predict(1.0, 0.0, 0.0)
        drifted = ekf.position_sigma
        assert ekf.update_map_match((20.0, 0.0, 0.0))
        assert ekf.position_sigma < drifted

    def test_wild_measurement_gated_out(self):
        ekf = PoseEKF()
        ekf.predict(1.0, 0.0, 0.0)
        assert not ekf.update_map_match((500.0, 500.0, 3.0))
        assert ekf.updates_rejected == 1
