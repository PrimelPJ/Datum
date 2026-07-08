"""Upload a directory of map tiles to S3 and index them in DynamoDB.

Usage:
    python upload_tiles.py --tile-dir ./tiles --bucket datum-map-tiles \
        --table datum-tile-index --version 2

The tile files are exactly what datum_core.simworld.write_tiles (or a
real mapping pipeline) produces, so the local replay path and the
cloud path share one format. Uploading a new version does not disturb
vehicles mid-drive: the index flips to the new version atomically per
tile, and tiles are immutable per version prefix.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import boto3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile-dir", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    s3 = boto3.client("s3", region_name=args.region)
    table = boto3.resource("dynamodb", region_name=args.region).Table(args.table)

    tile_files = sorted(Path(args.tile_dir).glob("t_*.json"))
    print(f"uploading {len(tile_files)} tiles as version {args.version}")

    for path in tile_files:
        key = path.stem
        s3_key = f"tiles/v{args.version}/{key}.json"
        s3.upload_file(str(path), args.bucket, s3_key)
        table.put_item(
            Item={
                "tile_key": key,
                "version": args.version,
                "s3_uri": f"s3://{args.bucket}/{s3_key}",
            }
        )

    print("done. vehicles pick up the new version on their next tile fetch.")


if __name__ == "__main__":
    main()
