"""Register two RGB8 exposures and frame their fusion on the common field of view."""

from __future__ import annotations

import cv2
import numpy as np


def _thumbnail(image, long_edge):
    height, width = image.shape[:2]
    scale = min(1.0, long_edge / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    thumb = image if (h, w) == (height, width) else cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    sx, sy = w / width, h / height
    # OpenCV resize maps pixel centers, including the half-pixel translation.
    return thumb, np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])


def _project(matrix, points):
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(xy, matrix).reshape(-1, 2)


def _corners(shape):
    h, w = shape[:2]
    return np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def _features(image):
    thumb, scale = _thumbnail(image, 1152)
    if min(thumb.shape[:2]) < 8:
        return np.empty((0, 2), np.float32), None, scale
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    keypoints, desc = cv2.SIFT_create(nfeatures=3200, contrastThreshold=0.013).detectAndCompute(gray, None)
    points = np.float32([key.pt for key in keypoints]).reshape(-1, 2)
    if desc is not None:
        desc /= desc.sum(axis=1, keepdims=True).clip(min=1e-8)
        desc = np.sqrt(desc)
    return points, desc, scale


def _matches(first, second):
    a, da, _ = first
    b, db, _ = second
    if min(len(a), len(b)) < 2:
        return a[:0], b[:0]
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def neighbors(src, dst):
        return {
            m.queryIdx: m.trainIdx
            for m, n in matcher.knnMatch(src, dst, k=2)
            if m.distance < 0.8 * n.distance
        }

    forward, reverse = neighbors(da, db), neighbors(db, da)
    used_a, used_b, pairs = set(), set(), []
    for i, j in forward.items():
        x, y = tuple(np.rint(a[i]).astype(int)), tuple(np.rint(b[j]).astype(int))
        if reverse.get(j) == i and x not in used_a and y not in used_b:
            used_a.add(x)
            used_b.add(y)
            pairs.append((i, j))
    if not pairs:
        return a[:0], b[:0]
    i, j = np.array(pairs).T
    return a[i], b[j]


def _fit(kind, a, b):
    cv2.setRNGSeed(42)
    if kind == "projective":
        return cv2.findHomography(a, b, cv2.RANSAC, 2.0, maxIters=3000, confidence=0.995)
    fit = cv2.estimateAffinePartial2D if kind == "similarity" else cv2.estimateAffine2D
    matrix, mask = fit(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=3000, confidence=0.995, refineIters=10
    )
    return (np.vstack((matrix, [0.0, 0.0, 1.0])) if matrix is not None else None), mask


def _matched_motion(a, b, sa, sb, shape):
    """Fit source to destination. Return identity to keep the view or None for insufficient support."""
    if len(a) < 24:
        return None
    h, w = shape[:2]
    tw, th = w * sa[0, 0], h * sa[1, 1]
    held = ((a[:, 0] * 8 / tw).astype(int) + 2 * (a[:, 1] * 8 / th).astype(int)) % 4 == 0
    if held.sum() < 6 or (~held).sum() < 16:
        return None
    points, destinations = a[~held], b[~held]
    corners = _corners(shape)
    best, best_error = None, np.inf
    for kind in ("similarity", "affine", "projective"):
        matrix, mask = _fit(kind, points, destinations)
        if matrix is None:
            continue
        support = mask.ravel().astype(bool)
        if support.sum() < 14 or support.mean() < 0.45:
            continue
        area = cv2.contourArea(cv2.convexHull(points[support])) / (tw * th)
        native = np.linalg.inv(sb) @ matrix @ sa
        quad = _project(native, corners).astype(np.float32)
        if (
            area < 0.12
            or not cv2.isContourConvex(quad)
            or cv2.contourArea(quad, oriented=True) <= 0
            or np.linalg.norm(quad - corners, axis=1).max() > 0.12 * np.hypot(w, h)
        ):
            continue
        error = np.linalg.norm(_project(matrix, a[held]) - b[held], axis=1)
        median = np.median(error)
        if (error < 3).mean() < 0.55 or median > 1.8:
            continue
        if best is None or (median < 0.8 * best_error and best_error - median > 0.12):
            best, best_error = native, median
    if best is None:
        return None
    p, q = _project(np.linalg.inv(sa), a[held]), _project(np.linalg.inv(sb), b[held])
    motion = np.median(np.linalg.norm(p - q, axis=1))
    residual = np.median(np.linalg.norm(_project(best, p) - q, axis=1))
    return np.eye(3) if motion < 2.5 or residual > 0.6 * motion else best / best[2, 2]


def _feature_motion(dark, bright, features=None):
    a, b = features if features is not None else (_features(dark), _features(bright))
    return _matched_motion(*_matches(a, b), a[2], b[2], dark.shape)


def _rank_patch(patch):
    hist = np.bincount(patch.ravel(), minlength=256)
    rank = ((np.cumsum(hist) - 0.5 * hist) / patch.size).astype(np.float32)[patch]
    return rank - cv2.GaussianBlur(rank, (0, 0), 4.0)


def _translation(dark, bright):
    """Vote across separated rank-normalized windows when too few features are co-visible."""
    a, scale = _thumbnail(dark, 1024)
    b, _ = _thumbnail(bright, 1024)
    a, b = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (a, b))
    h, w = a.shape
    side = 2 * (min(h, w) // 7)
    if side < 4:
        return np.eye(3)
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    votes = []
    for row, y in enumerate(np.linspace(0, h - side, 4).round().astype(int)):
        for col, x in enumerate(np.linspace(0, w - side, 5).round().astype(int)):
            u, o = (_rank_patch(frame[y : y + side, x : x + side]) for frame in (a, b))
            delta, response = cv2.phaseCorrelate(u, o, window)
            if response >= 0.08 and np.linalg.norm(delta) < side / 4:
                votes.append((row, col, *delta))
    if len(votes) < 6:
        return np.eye(3)
    votes = np.array(votes)
    shifts = votes[:, 2:]
    agrees = np.linalg.norm(shifts[:, None] - shifts[None], axis=2) <= 1.35
    selected = votes[agrees[agrees.sum(axis=1).argmax()]]
    even = (selected[:, 0] + selected[:, 1]) % 2 == 0
    if (
        len(selected) < max(6, 0.55 * len(votes))
        or min(even.sum(), (~even).sum()) < 2
        or np.ptp(selected[:, 0]) < 2
        or np.ptp(selected[:, 1]) < 2
    ):
        return np.eye(3)
    difference = np.median(selected[even, 2:], axis=0) - np.median(selected[~even, 2:], axis=0)
    shift = np.median(selected[:, 2:], axis=0) / np.diag(scale)[:2]
    matrix = np.eye(3)
    if np.linalg.norm(difference) <= 1 and np.linalg.norm(shift) >= 2.5:
        matrix[:2, 2] = shift
    return matrix


def _common_frame(corners, first, second):
    a, b = (_project(t, corners).astype(np.float32) for t in (first, second))
    area, polygon = cv2.intersectConvexConvex(a, b)
    if area <= 0:
        return None
    area, polygon = cv2.intersectConvexConvex(polygon, corners)
    if area <= 0:
        return None
    polygon = polygon.reshape(-1, 2)
    center = (polygon.min(axis=0) + polygon.max(axis=0)) * 0.5
    canvas_center = corners[2].astype(np.float64) / 2
    offsets = corners - canvas_center.astype(np.float32)

    # For a fixed center and aspect ratio, nesting rectangles makes containment monotone.
    def contains(fraction):
        return all(
            cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
            for x, y in center + fraction * offsets
        )

    if not contains(0.0):
        center = polygon.mean(axis=0)
    lo, hi = (0.5 if contains(0.5) else 0.0), 1.0
    for _ in range(16):
        fraction = (lo + hi) / 2
        if contains(fraction):
            lo = fraction
        else:
            hi = fraction
    if lo == 0:
        return None
    zoom = 1 / lo
    dx, dy = canvas_center - zoom * center
    return np.array([[zoom, 0, dx], [0, zoom, dy], [0, 0, 1.0]])


def _exposure_lut(source, target):
    levels = np.arange(256)
    curves = []
    for c in range(3):
        a = np.bincount(source[..., c].ravel(), minlength=256).cumsum()
        b = np.bincount(target[..., c].ravel(), minlength=256).cumsum()
        curves.append(
            np.interp(
                (a - 0.5 * np.diff(a, prepend=0)) / a[-1], (b - 0.5 * np.diff(b, prepend=0)) / b[-1], levels
            )
        )
    return np.rint(np.stack(curves, axis=1)).astype(np.uint8)


def reframe_rgb(image, matrix):
    """Resample RGB to the original dimensions with the supplied source-to-output transform."""
    h, w = image.shape[:2]
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def exposure_geometry(dark, bright, features=None):
    """Estimate source-to-midpoint maps and the final common-view framing from the two inputs."""
    if dark.shape != bright.shape:
        raise ValueError("Exposure alignment requires two RGB images of equal dimensions.")
    h, w = dark.shape[:2]
    if min(h, w) < 32:
        return None
    motion = _feature_motion(dark, bright, features)
    if motion is None:
        motion = _translation(dark, bright)
    if np.array_equal(motion, np.eye(3)):
        return None
    corners = _corners(dark.shape)
    half = 0.5 * corners + 0.5 * _project(motion, corners)
    first = cv2.getPerspectiveTransform(corners, half.astype(np.float32))
    second = first @ np.linalg.inv(motion)
    crop = _common_frame(corners, first, second)
    return None if crop is None else (first, second, crop)


def align_exposures(dark, bright):
    """Return midpoint RGB inputs and the optional common-view transform for the stitched result."""
    geometry = exposure_geometry(dark, bright)
    if geometry is None:
        return dark, bright, None
    first, second, crop = geometry
    a, b = warp_exposure_pair(dark, bright, first, second)
    return a, b, crop


def warp_exposure_pair(dark, bright, first, second):
    """Render the two midpoint frames given their already-estimated geometry."""
    h, w = dark.shape[:2]
    frames = [reframe_rgb(image, t) for image, t in ((dark, first), (bright, second))]
    ones = np.ones((h, w), np.uint8)
    masks = [
        cv2.warpPerspective(ones, t, (w, h), flags=cv2.INTER_NEAREST).astype(bool) for t in (first, second)
    ]
    # Boundary tiles still need plausible exposure context before their final common crop.
    shared = (masks[0] & masks[1])[::8, ::8]
    samples = [img[::8, ::8][shared] for img in frames]
    for i in (0, 1):
        missing = ~masks[i] & masks[1 - i]
        if missing.any():
            lut = _exposure_lut(samples[1 - i], samples[i])
            frames[i][missing] = lut[frames[1 - i][missing], np.arange(3)]
    return frames[0], frames[1]
