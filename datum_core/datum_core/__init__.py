"""datum_core: dependency-light localization logic for Datum.

Everything here runs with numpy alone. ROS2 wrappers live in
datum_ros; AWS infrastructure lives in cloud/.
"""

from .ekf import PoseEKF
from .map_client import LocalTileStore, TileClient
from .masking import boxes_to_mask, filter_features, mask_coverage
from .matching import icp_2d
from .pipeline import LocalizationPipeline
from .tiles import MapTile, neighbor_keys, tile_key

__all__ = [
    "PoseEKF",
    "LocalTileStore",
    "TileClient",
    "boxes_to_mask",
    "filter_features",
    "mask_coverage",
    "icp_2d",
    "LocalizationPipeline",
    "MapTile",
    "neighbor_keys",
    "tile_key",
]

__version__ = "0.1.0"
