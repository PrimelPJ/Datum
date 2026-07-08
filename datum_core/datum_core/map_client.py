"""Map tile client.

The localization node asks for tiles by key. The client serves them
from an in-memory LRU cache, falling back to a backend:

- LocalTileStore: a directory of JSON tiles. Used in simulation,
  dataset replay, and tests. No network, no credentials.
- S3TileStore: fetches tiles from an S3 bucket, with tile metadata
  (version, bounds) in DynamoDB. This is the production path; boto3 is
  imported lazily so the rest of the package works without it.

Both stores expose the same get(key) -> MapTile | None interface, so
the ROS node code is identical on a bench and on a vehicle.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from .tiles import MapTile, neighbor_keys


class LocalTileStore:
    """Reads tiles from a directory of <key>.json files."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def get(self, key: str) -> MapTile | None:
        path = self.root / f"{key}.json"
        if not path.exists():
            return None
        return MapTile.from_json(path.read_text())


class S3TileStore:
    """Reads tiles from S3, checking DynamoDB for the current version.

    Table schema (see cloud/terraform/main.tf):
      partition key: tile_key (S)
      attributes: version (N), s3_uri (S)
    """

    def __init__(self, bucket: str, table: str, region: str = "us-east-1"):
        import boto3  # lazy: only needed on the AWS path

        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region)
        self.ddb = boto3.resource("dynamodb", region_name=region).Table(table)

    def get(self, key: str) -> MapTile | None:
        item = self.ddb.get_item(Key={"tile_key": key}).get("Item")
        if item is None:
            return None
        obj = self.s3.get_object(Bucket=self.bucket, Key=f"tiles/v{item['version']}/{key}.json")
        return MapTile.from_json(obj["Body"].read().decode())


class TileClient:
    """LRU-cached front end over a tile store, with prefetch."""

    def __init__(self, store, cache_size: int = 32):
        self.store = store
        self.cache: OrderedDict[str, MapTile] = OrderedDict()
        self.cache_size = cache_size
        self.misses = 0
        self.hits = 0

    def get(self, key: str) -> MapTile | None:
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        tile = self.store.get(key)
        if tile is not None:
            self.cache[key] = tile
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return tile

    def prefetch_around(self, x: float, y: float, ring: int = 1) -> int:
        """Warm the cache for the tiles around (x, y). Returns count loaded."""
        loaded = 0
        for key in neighbor_keys(x, y, ring=ring):
            if self.get(key) is not None:
                loaded += 1
        return loaded

    def landmarks_around(self, x: float, y: float, ring: int = 1):
        """All landmark points from the tile block around (x, y)."""
        points: list[list[float]] = []
        for key in neighbor_keys(x, y, ring=ring):
            tile = self.get(key)
            if tile is not None:
                points.extend(tile.landmarks)
        return points
