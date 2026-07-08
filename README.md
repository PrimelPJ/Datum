# Datum

HD-map localization that stays accurate in dynamic scenes, built for cheap vision sensors.

A vehicle that localizes by matching camera features against a prior map has a problem: half of what the camera sees is other cars and pedestrians, and matching against things that move produces poses that drift or jump. Datum solves this the way commercial HD-mapping stacks do. It detects the dynamic objects with a segmentation model, masks their features out, registers only the static remainder against map landmarks, and fuses the result with odometry in an EKF so the pose stays smooth between good matches and pinned down by them.

The design goal is low-cost sensing: a camera and wheel odometry instead of a survey-grade GNSS/INS. The map does the work the expensive hardware would have done.

## Results

From `python demo.py`, a 240 m simulated drive with realistic odometry noise:

| Estimator | Mean position error | Max error |
|---|---|---|
| Dead reckoning (odometry only) | 2.05 m | grows without bound |
| Datum (mask + match + fuse) | 0.07 m | 0.29 m |
| Datum with 30% dynamic clutter injected | 0.07 m | 0.29 m |

The last row is the point: with a third of the observed points coming from simulated moving objects, masking removes them before matching and accuracy is unchanged.

## How it works

```
camera frame ──► masking node ──► dynamic mask ─┐
                 (ONNX segmentation)            │
feature points ─────────────────────────────────┤
                                                ▼
wheel odometry ──► EKF predict ──► localization node ──► /datum/pose ──► Nav2
                                     │        ▲
                                     ▼        │ map-match update
                              ICP against map landmarks
                                     ▲
                              tile client (LRU cache)
                                     ▲
                     local tile files  or  S3 + DynamoDB
```

Per frame: features that fall inside the dynamic mask are dropped, the survivors are transformed by the current pose estimate and registered against the landmarks from the surrounding 3x3 block of map tiles (point-to-point ICP with a closed-form SVD solve), and the resulting pose measurement passes a chi-square gate before the EKF fuses it. If the scene is too dynamic (mask covers over 55% of the frame) or the match residual is poor, the frame is skipped and the filter coasts on odometry. Diagnostics report which of those happened.

The map is a grid of 100 m JSON tiles. The vehicle prefetches the block around itself so a tile boundary never blocks the control loop, and the same tile format is served from a local directory (simulation, tests) or from S3 with a DynamoDB version index (production), so the node graph is identical on a bench and on a vehicle.

## Layout

```
datum_core/   pure Python + numpy: masking, ICP, EKF, tiles, pipeline. Fully unit tested, no ROS.
datum_ros/    ROS2 Jazzy nodes wrapping datum_core: masking_node, localization_node.
launch/       bringup for the two-node stack.
cloud/        terraform for S3/DynamoDB/IAM, tile uploader, SageMaker training entry point.
tests/        15 tests including two end-to-end drives (clean and cluttered).
demo.py       the whole pipeline on a simulated drive, no ROS required.
```

## Run it

No ROS needed for the core:

```bash
pip install -e ./datum_core
python demo.py
pytest
```

With ROS2 Jazzy, build `datum_ros` in a colcon workspace and:

```bash
ros2 launch datum_ros datum.launch.py tile_dir:=/opt/datum/tiles
```

Point it at AWS instead of local tiles:

```bash
ros2 launch datum_ros datum.launch.py tile_backend:=s3 \
    s3_bucket:=datum-map-tiles ddb_table:=datum-tile-index
```

The infrastructure those two arguments refer to is `terraform apply` away (see `cloud/terraform/main.tf`), and `cloud/tile_ingest/upload_tiles.py` ships a tile directory to it.

## The ML side

The masking model is a DeepLabV3-MobileNetV3 segmentation network fine-tuned on Cityscapes dynamic classes and exported to ONNX (`cloud/sagemaker/train.py` is the SageMaker entry point). The vehicle only ever sees the ONNX file; the masking node watches the file and hot-swaps the inference session when a fleet update replaces it. The model is small on purpose: the target is Jetson-class compute and masking runs at camera rate ahead of localization, so latency budget beats a few points of mIoU.

`datum_core.masking` is model-agnostic (it consumes any boolean mask), which is why the entire pipeline is testable without weights or a GPU.

## What is real and what is a seam

The math (masking, ICP, EKF, tiling, the frame pipeline) is real, tested, and produces the numbers above. The ROS2 nodes are complete but need Jazzy to launch. The Terraform is deployable. Three things are deliberate seams for a production build: the point-to-point ICP would become point-to-line ICP or NDT, the feature extractor and ground-plane projection are assumed upstream (dataset replay from KITTI or nuScenes slots in here), and vehicle credential exchange would go through the AWS IoT credential provider as the IAM trust policy already anticipates.

## License

MIT
