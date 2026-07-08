"""HD map tile grid.

The map is partitioned into square tiles on a local Cartesian grid
(east-north, meters). Each tile has a stable string key so the same
scheme works as a DynamoDB partition key, an S3 object prefix, and a
local cache filename.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field


TILE_SIZE_M = 100.0


def tile_key(x: float, y: float, size: float = TILE_SIZE_M) -> str:
    """Return the tile key containing point (x, y).

    Keys look like "t_-2_14" (column index, row index). Stable,
    human readable, and safe as an S3 key or DynamoDB partition key.
    """
    col = math.floor(x / size)
    row = math.floor(y / size)
    return f"t_{col}_{row}"


def neighbor_keys(x: float, y: float, ring: int = 1, size: float = TILE_SIZE_M) -> list[str]:
    """Keys for the (2*ring+1)^2 block of tiles centered on (x, y).

    The vehicle prefetches ring=1 (a 3x3 block, 300 m square at the
    default tile size) so localization never waits on the network at a
    tile boundary.
    """
    col = math.floor(x / size)
    row = math.floor(y / size)
    keys = []
    for dr in range(-ring, ring + 1):
        for dc in range(-ring, ring + 1):
            keys.append(f"t_{col + dc}_{row + dr}")
    return keys


@dataclass
class MapTile:
    """One tile of the HD map.

    landmarks: Nx2 list of static feature points (pole bases, curb
    corners, lane paint endpoints) in map frame meters. This is the
    minimal representation that supports point-based localization; a
    production map would add lane geometry and semantics.
    """

    key: str
    landmarks: list[list[float]] = field(default_factory=list)
    version: int = 1

    def to_json(self) -> str:
        return json.dumps({"key": self.key, "version": self.version, "landmarks": self.landmarks})

    @classmethod
    def from_json(cls, blob: str) -> "MapTile":
        d = json.loads(blob)
        return cls(key=d["key"], landmarks=d["landmarks"], version=d.get("version", 1))
