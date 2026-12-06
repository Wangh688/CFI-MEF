"""RGB reference scores and MEFB channel-averaged image metrics."""

import numpy as np

EPS = 1e-12


def psnr(ref: np.ndarray, fused: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((ref - fused) ** 2))
    if mse <= EPS:
        return float("inf")
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def ssim(ref: np.ndarray, fused: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except Exception as exc:
        raise ImportError("SSIM requires scikit-image. Install: pip install scikit-image") from exc
    return float(structural_similarity(ref, fused, data_range=1.0, channel_axis=-1))


def ms_ssim(ref: np.ndarray, fused: np.ndarray) -> float:
    """Five-scale RGB MS-SSIM with the evaluation protocol's 180-pixel minimum."""
    import torch
    from pytorch_msssim import ms_ssim as torch_ms_ssim

    h, w = ref.shape[:2]
    if min(h, w) < 180:
        return float("nan")

    x = torch.from_numpy(ref.transpose(2, 0, 1)).unsqueeze(0).float()
    y = torch.from_numpy(fused.transpose(2, 0, 1)).unsqueeze(0).float()
    with torch.no_grad():
        return float(torch_ms_ssim(x, y, data_range=1.0).item())


def _as_mefb_uint8_float(img: np.ndarray) -> np.ndarray:
    """Return MEFB/MATLAB-style image values as float64 in the 0..255 domain."""
    arr = np.asarray(img)
    if arr.dtype.kind in "ui":
        return arr.astype(np.float64).clip(0.0, 255.0)
    arr = arr.astype(np.float64)
    if arr.size == 0:
        return arr
    if np.nanmax(arr) <= 1.0 + 1e-6:
        arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0)
    return np.clip(arr, 0.0, 255.0)


def _mefb_channels(img: np.ndarray) -> list[np.ndarray]:
    """Split images into channels for the EN, SD, AG, and Qabf metrics."""
    arr = _as_mefb_uint8_float(img)
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3 and arr.shape[2] == 1:
        return [arr[..., 0]]
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return [arr[..., 0], arr[..., 1], arr[..., 2]]
    raise ValueError(f"Unsupported image shape for MEFB metric: {arr.shape}")


def _mean_channel_metric(img: np.ndarray, fn) -> float:
    values = [fn(channel) for channel in _mefb_channels(img)]
    return float(float(np.mean(values))) if values else float("nan")


def _mean_source_metric(src1: np.ndarray, src2: np.ndarray, fused: np.ndarray, fn) -> float:
    ch1 = _mefb_channels(src1)
    ch2 = _mefb_channels(src2)
    chf = _mefb_channels(fused)
    n = min(len(ch1), len(ch2), len(chf))
    if n == 0:
        return float("nan")
    return float(float(np.mean([fn(ch1[i], ch2[i], chf[i]) for i in range(n)])))


def entropy(img: np.ndarray, bins: int = 256) -> float:
    """MEFB Entropy (EN): 256-bin entropy in the 0..255 domain, channel-averaged."""
    del bins

    def one(channel: np.ndarray) -> float:
        values = np.floor(channel).astype(np.int64).clip(0, 255).ravel()
        hist = np.bincount(values, minlength=256).astype(np.float64)
        p = hist / (hist.sum() + EPS)
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))

    return _mean_channel_metric(img, one)


def sd(img: np.ndarray) -> float:
    """MEFB standard deviation (SD): population std in 0..255, channel-averaged."""
    return _mean_channel_metric(img, lambda channel: float(np.std(channel)))


def ag(img: np.ndarray) -> float:
    """MEFB average gradient (AG): MATLAB gradient formula, channel-averaged."""

    def one(channel: np.ndarray) -> float:
        gy, gx = np.gradient(channel.astype(np.float64), 1.0, 1.0)
        score_map = np.sqrt((gx * gx + gy * gy) / 2.0)
        rows, cols = channel.shape
        denom = max((rows - 1) * (cols - 1), 1)
        return float(np.sum(score_map) / denom)

    return _mean_channel_metric(img, one)


def qabf(src1: np.ndarray, src2: np.ndarray, fused: np.ndarray) -> float:
    """MEFB Qabf: Xydeas-Petrovic edge preservation metric, channel-averaged."""

    def one(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
        try:
            from scipy.signal import convolve2d
        except Exception as exc:
            raise ImportError("Qabf requires scipy. Install: pip install scipy") from exc

        h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
        h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)

        def grad_and_angle(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sx = convolve2d(x.astype(np.float64), h3, mode="same", boundary="fill", fillvalue=0.0)
            sy = convolve2d(x.astype(np.float64), h1, mode="same", boundary="fill", fillvalue=0.0)
            g = np.sqrt(sx * sx + sy * sy)
            angle = np.empty_like(g)
            zero_mask = sx == 0
            angle[zero_mask] = np.pi / 2.0
            angle[~zero_mask] = np.arctan(sy[~zero_mask] / sx[~zero_mask])
            return g, angle

        g_a, alpha_a = grad_and_angle(a)
        g_b, alpha_b = grad_and_angle(b)
        g_f, alpha_f = grad_and_angle(f)
        tg, kg, dg = 0.9994, -15.0, 0.5
        ta, ka, da = 0.9879, -22.0, 0.8

        def q_one(g_s: np.ndarray, alpha_s: np.ndarray) -> np.ndarray:
            ratio = np.zeros_like(g_s, dtype=np.float64)
            stronger_source = g_s > g_f
            equal = g_s == g_f
            weaker_source = ~(stronger_source | equal)
            ratio[stronger_source] = np.divide(
                g_f[stronger_source],
                g_s[stronger_source],
                out=np.zeros_like(g_f[stronger_source]),
                where=g_s[stronger_source] != 0,
            )
            ratio[equal] = g_f[equal]
            ratio[weaker_source] = np.divide(
                g_s[weaker_source],
                g_f[weaker_source],
                out=np.zeros_like(g_s[weaker_source]),
                where=g_f[weaker_source] != 0,
            )
            angle_ratio = 1.0 - np.abs(alpha_s - alpha_f) / (np.pi / 2.0)
            qg = tg / (1.0 + np.exp(kg * (ratio - dg)))
            qa = ta / (1.0 + np.exp(ka * (angle_ratio - da)))
            return qg * qa

        q_af = q_one(g_a, alpha_a)
        q_bf = q_one(g_b, alpha_b)
        denominator = float(np.sum(g_a + g_b))
        if denominator <= EPS:
            return float("nan")
        numerator = float(np.sum(q_af * g_a + q_bf * g_b))
        return numerator / denominator

    return _mean_source_metric(src1, src2, fused, one)
