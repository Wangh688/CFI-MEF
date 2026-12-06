"""Multi-scale MEF-SSIM, adapted from the MATLAB implementation distributed by MEFB.

Copyright(c) 2015 Kede Ma, Kai Zeng and Zhou Wang
All Rights Reserved.

Permission to use, copy, or modify this software and its documentation
for educational and research purposes only and without fee is hereby
granted, provided that this copyright notice and the original authors'
names appear on all copies and supporting documentation. This program
shall not be used, rewritten, or adapted as the basis of a commercial
software or hardware product without first obtaining permission of the
authors. The authors make no representations about the suitability of
this software for any purpose. It is provided "as is" without express
or implied warranty.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


_MATLAB_RGB2GRAY_WEIGHTS = np.array(
    [0.298936021293775, 0.587043074451121, 0.114020904255103],
    dtype=np.float64,
)


def _matlab_gray255(image: np.ndarray) -> np.ndarray:
    """Match MATLAB rgb2gray(uint8) and return float64 in [0, 255]."""
    array = np.asarray(image)
    if array.ndim == 2:
        gray = array.astype(np.float64)
        if array.dtype.kind not in "ui" and array.size and np.nanmax(array) <= 1.0 + 1e-6:
            gray = np.rint(np.clip(gray, 0.0, 1.0) * 255.0)
        return np.clip(gray, 0.0, 255.0)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"Expected an RGB image with shape [H,W,3], got {array.shape}.")

    rgb = array[..., :3].astype(np.float64)
    if array.dtype.kind not in "ui" and array.size and np.nanmax(array) <= 1.0 + 1e-6:
        rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0)
    else:
        rgb = np.clip(rgb, 0.0, 255.0)
    return np.rint(np.tensordot(rgb, _MATLAB_RGB2GRAY_WEIGHTS, axes=([-1], [0]))).clip(0.0, 255.0)


def _gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError(f"Gaussian window size must be a positive odd integer, got {size}.")
    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel


def _valid_separable_filter(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Equivalent to filter2(outer(kernel, kernel), image, 'valid')."""
    try:
        from scipy.ndimage import correlate1d
    except Exception as exc:
        raise ImportError("Official MEF-SSIM requires scipy. Install: pip install scipy") from exc

    radius = int(kernel.size // 2)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got {image.shape}.")
    if min(image.shape) < kernel.size:
        raise ValueError(
            f"Image shape {image.shape} is smaller than the {kernel.size}x{kernel.size} MEF-SSIM window."
        )
    filtered = correlate1d(image, kernel, axis=0, mode="constant", cval=0.0)
    filtered = correlate1d(filtered, kernel, axis=1, mode="constant", cval=0.0)
    if radius == 0:
        return filtered
    return filtered[radius:-radius, radius:-radius]


def _downsample_matlab_2x(image: np.ndarray) -> np.ndarray:
    """Match imfilter(x, ones(2)/4, 'symmetric', 'same') sampled at 1:2:end."""
    pad_bottom = int(image.shape[0] % 2)
    pad_right = int(image.shape[1] % 2)
    if pad_bottom or pad_right:
        image = np.pad(image, ((0, pad_bottom), (0, pad_right)), mode="edge")
    return (
        image[0::2, 0::2]
        + image[1::2, 0::2]
        + image[0::2, 1::2]
        + image[1::2, 1::2]
    ) * 0.25


def _mef_ssim_gray(
    source_sequence: Sequence[np.ndarray],
    fused: np.ndarray,
    *,
    k: float = 0.03,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Vectorized equivalent of MEFB/metrics/mef_ssim.m for grayscale images."""
    sources = [np.asarray(source, dtype=np.float64) for source in source_sequence]
    fused = np.asarray(fused, dtype=np.float64)
    if len(sources) < 2:
        raise ValueError("MEF-SSIM requires at least two source exposures.")
    if any(source.shape != fused.shape for source in sources):
        shapes = [source.shape for source in sources]
        raise ValueError(f"MEF-SSIM image size mismatch: sources={shapes}, fused={fused.shape}.")

    gaussian = _gaussian_kernel_1d(window_size, sigma)
    box = np.full(window_size, 1.0 / float(window_size), dtype=np.float64)
    pixel_count = float(window_size * window_size)
    eps = np.finfo(np.float64).eps

    box_means = [_valid_separable_filter(source, box) for source in sources]
    centered_energy = []
    edge_energy = []
    for source, mean in zip(sources, box_means):
        local_square_sum = pixel_count * _valid_separable_filter(source * source, box)
        energy = np.maximum(local_square_sum - pixel_count * mean * mean, 0.0)
        centered_energy.append(energy)
        edge_energy.append(np.sqrt(energy) + 0.001)

    source_sum = np.sum(np.stack(sources, axis=0), axis=0)
    mean_sum = np.sum(np.stack(box_means, axis=0), axis=0)
    numerator_sq = (
        pixel_count * _valid_separable_filter(source_sum * source_sum, box)
        - pixel_count * mean_sum * mean_sum
    )
    numerator = np.sqrt(np.maximum(numerator_sq, 0.0))
    denominator = np.sum(
        np.stack([np.sqrt(energy) for energy in centered_energy], axis=0),
        axis=0,
    )
    consistency = (numerator + eps) / (denominator + eps)
    consistency = np.where(consistency > 1.0, 1.0 - eps, consistency)
    consistency = np.where(consistency < 0.0, eps, consistency)

    exponent = np.tan((np.pi / 2.0) * consistency)
    exponent = np.minimum(exponent, 10.0)
    edge_stack = np.stack(edge_energy, axis=0)
    weight_stack = np.power(edge_stack / float(window_size), exponent[None, ...]) + eps
    weight_stack /= np.sum(weight_stack, axis=0, keepdims=True)
    alpha = weight_stack / edge_stack

    # The official loop builds one synthetic reference patch per valid pixel.
    # The following local moments are the same calculation expanded algebraically.
    reference_norm_sq = np.zeros_like(consistency)
    reference_second = np.zeros_like(consistency)
    gaussian_means = [_valid_separable_filter(source, gaussian) for source in sources]
    reference_mean_unscaled = np.zeros_like(consistency)

    for index, (mean, gaussian_mean) in enumerate(zip(box_means, gaussian_means)):
        reference_mean_unscaled += alpha[index] * (gaussian_mean - mean)

    for left, source_left in enumerate(sources):
        for right in range(left, len(sources)):
            source_right = sources[right]
            symmetry_factor = 1.0 if left == right else 2.0
            box_cross_sum = pixel_count * _valid_separable_filter(source_left * source_right, box)
            centered_dot = box_cross_sum - pixel_count * box_means[left] * box_means[right]
            reference_norm_sq += symmetry_factor * alpha[left] * alpha[right] * centered_dot

            gaussian_cross = _valid_separable_filter(source_left * source_right, gaussian)
            centered_gaussian_cross = (
                gaussian_cross
                - box_means[left] * gaussian_means[right]
                - box_means[right] * gaussian_means[left]
                + box_means[left] * box_means[right]
            )
            reference_second += (
                symmetry_factor * alpha[left] * alpha[right] * centered_gaussian_cross
            )

    reference_norm = np.sqrt(np.maximum(reference_norm_sq, 0.0))
    max_edge = np.max(edge_stack, axis=0)
    scale = np.divide(
        max_edge,
        reference_norm,
        out=np.zeros_like(reference_norm),
        where=reference_norm > 0.0,
    )
    reference_mean = scale * reference_mean_unscaled
    reference_variance = scale * scale * reference_second - reference_mean * reference_mean

    fused_mean = _valid_separable_filter(fused, gaussian)
    fused_second = _valid_separable_filter(fused * fused, gaussian)
    fused_variance = fused_second - fused_mean * fused_mean

    reference_fused_cross = np.zeros_like(consistency)
    for index, source in enumerate(sources):
        cross = _valid_separable_filter(source * fused, gaussian)
        centered_cross = cross - box_means[index] * fused_mean
        reference_fused_cross += alpha[index] * centered_cross
    covariance = scale * reference_fused_cross - reference_mean * fused_mean

    c = (float(k) * 255.0) ** 2
    quality_map = (2.0 * covariance + c) / (reference_variance + fused_variance + c)
    return float(np.mean(quality_map, dtype=np.float64))


def mef_ms_ssim(
    src1: np.ndarray,
    src2: np.ndarray,
    fused: np.ndarray,
    *,
    k: float = 0.03,
    window_size: int = 11,
    sigma: float = 1.5,
    weights: Sequence[float] = (0.0448, 0.2856, 0.3001),
) -> float:
    """Multi-scale MEF-SSIM following the MATLAB implementation distributed with MEFB."""
    normalized_weights = np.asarray(tuple(weights), dtype=np.float64)
    if normalized_weights.ndim != 1 or normalized_weights.size == 0:
        raise ValueError("MEF-MS-SSIM weights must be a non-empty one-dimensional sequence.")
    normalized_weights /= np.sum(normalized_weights)

    sources = [_matlab_gray255(src1), _matlab_gray255(src2)]
    fused_gray = _matlab_gray255(fused)
    min_width = min(fused_gray.shape) / float(2 ** (normalized_weights.size - 1))
    if min_width < window_size:
        return float("nan")

    scores = []
    for level in range(normalized_weights.size):
        scores.append(
            _mef_ssim_gray(
                sources,
                fused_gray,
                k=k,
                window_size=window_size,
                sigma=sigma,
            )
        )
        if level + 1 < normalized_weights.size:
            sources = [_downsample_matlab_2x(source) for source in sources]
            fused_gray = _downsample_matlab_2x(fused_gray)

    score_array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(score_array).all() or np.any(score_array < 0.0):
        return float("nan")
    return float(np.prod(np.power(score_array, normalized_weights)))
