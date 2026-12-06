"""Geometry for SICE supervision in the same midpoint view used by the fusion network."""
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from data.alignment import (
    _common_frame, _corners, _features, _matched_motion, _matches, _project, exposure_geometry,
)


class TrainingGeometry(NamedTuple):
    dark: np.ndarray | None
    bright: np.ndarray | None
    target: np.ndarray | None
    box: tuple[int, int, int, int]


def _reference_points(reference, inputs, maps):
    source, dest = [], []
    for features, matrix in zip(inputs, maps):
        r, p = _matches(reference, features)
        if len(r):
            source.append(r)
            to_mid = features[2] @ matrix @ np.linalg.inv(features[2]) if matrix is not None else np.eye(3)
            dest.append(_project(to_mid, p))
    if not source:
        empty = np.empty((0, 2), np.float32)
        return empty, empty
    # A landmark seen in both exposures counts once. Drop conflicting midpoint locations.
    xy, inverse, counts = np.unique(np.concatenate(source), axis=0, return_inverse=True, return_counts=True)
    observations = np.concatenate(dest)
    centers = np.zeros((len(xy), 2))
    np.add.at(centers, inverse, observations)
    centers /= counts[:, None]
    keep = np.ones(len(xy), bool)
    keep[inverse[np.linalg.norm(observations - centers[inverse], axis=1) > 2]] = False
    return xy[keep], centers[keep].astype(np.float32)


def _inner_box(corners, frame):
    if frame is None:
        return 0, 0, int(corners[2, 0]) + 1, int(corners[2, 1]) + 1
    lo, hi = _project(np.linalg.inv(frame), corners[[0, 2]])
    return int(np.ceil(lo[0])), int(np.ceil(lo[1])), int(np.floor(hi[0])) + 1, int(np.floor(hi[1])) + 1


def estimate_training_geometry(dark, bright, target):
    """Fit the input geometry, register the training target, and intersect their valid crop regions."""
    corners = _corners(dark.shape)
    inputs = (_features(dark), _features(bright))
    geometry = exposure_geometry(dark, bright, inputs)
    first, second, crop = geometry if geometry is not None else (None, None, None)
    left, top, right, bottom = _inner_box(corners, crop)
    label = None
    if target is not None:
        reference = _features(target)
        a, b = _reference_points(reference, inputs, (first, second))
        label = _matched_motion(a, b, reference[2], inputs[0][2], dark.shape)
        if label is not None and not np.array_equal(label, np.eye(3)):
            frame = _common_frame(corners, np.eye(3), label)
            if frame is None:
                label = None
            else:
                x0, y0, x1, y1 = _inner_box(corners, frame)
                left, top, right, bottom = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
    return TrainingGeometry(first, second, label, (left, top, right, bottom))


def render_training_region(images, geometry, box):
    """Render the native training region and use an exact pixel crop for identity views."""
    x0, y0, x1, y1 = box
    origin = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    rendered = []
    for image, matrix in zip(images, (geometry.dark, geometry.bright, geometry.target)):
        if matrix is None or np.array_equal(matrix, np.eye(3)):
            rendered.append(image if box == (0, 0, *image.size) else image.crop(box))
        else:
            warp = cv2.warpPerspective(np.asarray(image), origin @ matrix, (x1 - x0, y1 - y0),
                                       flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            rendered.append(Image.fromarray(warp))
    return rendered
