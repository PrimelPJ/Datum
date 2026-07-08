# Datum architecture

This document explains how Datum runs on a real system and why each boundary is where it is.

## The system at runtime

On-vehicle, a Jetson-class computer runs everything in the control loop:

1. **masking_node** subscribes to the camera, runs the ONNX segmentation model, publishes a mono8 dynamic mask at camera rate.
2. **localization_node** subscribes to odometry (EKF predict, high rate), the mask, and ground-plane feature points. Per frame it drops masked features, runs ICP against the local map landmarks, gates the result twice (match quality, then chi-square against the filter), and publishes `/datum/pose` as `PoseWithCovarianceStamped` in the map frame.
3. **Nav2** consumes `/datum/pose` as its localization source. No Nav2 changes; Datum replaces AMCL in the graph.

AWS is entirely outside the control loop:

- **S3 + DynamoDB** hold the HD map as versioned 100 m tiles with an index table. The vehicle's tile client keeps an LRU cache and prefetches the 3x3 block around the current pose, so a network drop degrades to "no new tiles at the boundary" rather than "no pose". A vehicle driving at city speed crosses one tile boundary roughly every 50 seconds, and the fetch is a few KB, so a 4G/5G link is far more than enough.
- **SageMaker** trains the masking model and writes ONNX to a versioned model bucket. Deployment to the fleet is copying one file; the masking node hot-swaps on mtime change. There is no over-the-air framework required for the prototype, and the seam is exactly where AWS IoT Greengrass or fleet management would slot in.

## Why the pose measurement is gated twice

A wrong data association in a repetitive scene (a row of identical poles) produces a match that is internally confident and globally wrong. The first gate (`MatchResult.usable`: minimum inliers, maximum RMSE) rejects matches that fit poorly. The second gate (chi-square on the EKF innovation, 3 dof, 95%) rejects matches that fit well but disagree with everything the filter knows. Both fire in practice; the diagnostics topic reports which one.

## Why the mask, not outlier rejection alone

RANSAC-style outlier rejection inside ICP can absorb some dynamic points, but it fails exactly when it matters: a truck filling half the frame contributes a large, self-consistent cluster of points that outvotes the static minority. Semantic masking removes the cluster before it can vote. The `MAX_DYNAMIC_COVERAGE` check handles the extreme case where masking leaves too little to match, and the filter coasts.

## Why tiles, and why this key scheme

The map for a city does not fit in memory on embedded compute, and streaming it all would be wasteful. Square tiles on a local Cartesian grid give O(1) lookup from pose to key, and the string key `t_{col}_{row}` works unchanged as an S3 object name, a DynamoDB partition key, and a filename, which is what lets the local and cloud backends share one format and one client. Versioning is per tile in the index: a map update flips atomically per tile and old versions remain readable, so a vehicle mid-drive never sees a half-updated map.

## Coordinate frames

- **map**: fixed frame the HD map and the fused pose live in.
- **vehicle**: body frame; feature points arrive here after ground-plane projection.
- The pipeline transforms observations vehicle -> map using the prior pose, ICP solves the small residual correction in the map frame, and the correction composes with the prior to form the measurement. Working in the map frame keeps the correction small, which is what lets nearest-neighbor association converge in a handful of iterations.

## Failure modes and behavior

| Condition | Detected by | Behavior |
|---|---|---|
| Scene mostly dynamic | mask coverage > 55% | skip match, coast on odometry |
| Too few static features | ICP inlier count | skip match, coast |
| Poor geometric fit | ICP RMSE gate | skip match, coast |
| Match inconsistent with filter | chi-square gate | reject update, count it |
| Missing map tiles | tile client returns none | coast, diagnostics warn |
| Network loss | prefetch cache | continue on cached 3x3 block |
| Extended coasting | position sigma grows | downstream can slow or stop on covariance |

The unifying principle: every failure degrades to odometry with growing, honestly reported covariance. Nothing produces a confident wrong pose.

## Extending to production

- **Matcher**: swap `icp_2d` for point-to-line ICP or NDT behind the same `MatchResult` interface.
- **Features**: the prototype assumes an upstream extractor and ground-plane projection; KITTI or nuScenes replay is the intended validation path, publishing dataset detections as `/datum/features`.
- **Credentials**: the vehicle IAM role already trusts the AWS IoT credential provider, so on-board compute exchanges an X.509 device cert for temporary AWS credentials instead of holding long-lived keys.
- **Map building**: the tile format accepts landmarks from any source; a survey vehicle's mapping pipeline replaces `simworld.write_tiles`.
