"""Dynamic-object masking.

The reason Datum exists: a camera on a moving vehicle sees a scene
that is partly static (poles, curbs, buildings, lane paint) and partly
dynamic (cars, bikes, pedestrians). Matching against an HD map is only
valid on the static part, so detected features that fall inside a
dynamic-object mask are dropped before localization.

The segmentation model itself is pluggable. In production it is an
ONNX semantic segmentation network (see cloud/sagemaker/train.py for
the training job); in tests and replay it can be any callable that
returns a boolean HxW mask where True marks dynamic pixels. Keeping
this module free of any inference dependency is what lets the math be
unit tested without a GPU or model weights.
"""

from __future__ import annotations

import numpy as np

# COCO-style class ids treated as dynamic when a detector provides
# per-class masks. Person, bicycle, car, motorcycle, bus, truck.
DYNAMIC_CLASS_IDS = frozenset({0, 1, 2, 3, 5, 7})


def boxes_to_mask(boxes: np.ndarray, height: int, width: int, dilation_px: int = 4) -> np.ndarray:
    """Rasterize [x1, y1, x2, y2] detection boxes into a dynamic mask.

    dilation_px pads each box so feature points on object boundaries
    (wheel-ground contact, silhouette edges) are also rejected. Those
    edge points are the worst offenders for localization drift because
    they look like stable corners but move with the object.
    """
    mask = np.zeros((height, width), dtype=bool)
    for box in np.asarray(boxes, dtype=float).reshape(-1, 4):
        x1 = max(int(box[0]) - dilation_px, 0)
        y1 = max(int(box[1]) - dilation_px, 0)
        x2 = min(int(box[2]) + dilation_px, width)
        y2 = min(int(box[3]) + dilation_px, height)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def filter_features(points: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Nx2 pixel-coordinate feature points into (static, dynamic).

    Points outside the image bounds are treated as static; the map
    matcher will simply fail to associate them, which is safe.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return points, points.copy()
    h, w = mask.shape
    xs = points[:, 0].astype(int)
    ys = points[:, 1].astype(int)
    in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    dynamic = np.zeros(len(points), dtype=bool)
    dynamic[in_bounds] = mask[ys[in_bounds], xs[in_bounds]]
    return points[~dynamic], points[dynamic]


def mask_coverage(mask: np.ndarray) -> float:
    """Fraction of the frame covered by dynamic objects.

    The localization node uses this as a health signal: above a
    threshold (crowded intersection, truck filling the view) the
    map-match update is skipped for that frame and the EKF coasts on
    odometry, rather than matching on too few static points.
    """
    return float(np.count_nonzero(mask)) / mask.size
