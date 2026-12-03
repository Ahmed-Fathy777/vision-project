import sys; print("Running with:", sys.executable)
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import time
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import torch
import timm
from torchvision import transforms
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ==============================================================================
# 1. Stratified Data Splits
# ==============================================================================
def create_and_save_splits(
    data_root: Path,
    splits_dir: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
):
    try:
        OxfordIIITPet = import_module("torchvision.datasets").OxfordIIITPet
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "This script requires torchvision. Install it in the active Python environment."
        ) from exc

    splits_dir.mkdir(parents=True, exist_ok=True)
    trainval_ds = OxfordIIITPet(root=str(data_root), split="trainval", target_types="category", download=False)
    test_ds = OxfordIIITPet(root=str(data_root), split="test", target_types="category", download=False)

    labels = np.array([lbl for _, lbl in trainval_ds], dtype=np.int64)
    rng = np.random.default_rng(seed)

    train_idx, val_idx = [], []
    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(round(len(cls_indices) * val_fraction)))
        val_idx.extend(cls_indices[:n_val].tolist())
        train_idx.extend(cls_indices[n_val:].tolist())

    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    val_idx = np.array(sorted(val_idx), dtype=np.int64)
    test_idx = np.arange(len(test_ds), dtype=np.int64)

    np.save(splits_dir / "train_indices.npy", train_idx)
    np.save(splits_dir / "val_indices.npy", val_idx)
    np.save(splits_dir / "test_indices.npy", test_idx)

    summary = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "num_classes": int(len(np.unique(labels))),
    }
    with open(splits_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return train_idx, val_idx, test_idx


def load_dataset_splits(
    data_root: Path,
    splits_dir: Path,
    max_per_split: int | None = None,
):
    OxfordIIITPet = import_module("torchvision.datasets").OxfordIIITPet
    train_idx_path = splits_dir / "train_indices.npy"
    val_idx_path = splits_dir / "val_indices.npy"
    test_idx_path = splits_dir / "test_indices.npy"

    if not (train_idx_path.exists() and val_idx_path.exists() and test_idx_path.exists()):
        create_and_save_splits(data_root=data_root, splits_dir=splits_dir)

    train_idx = np.load(train_idx_path)
    val_idx = np.load(val_idx_path)
    test_idx = np.load(test_idx_path)

    if max_per_split is not None:
        train_idx = train_idx[:max_per_split]
        val_idx = val_idx[:max_per_split]
        test_idx = test_idx[:max_per_split]

    trainval_ds = OxfordIIITPet(root=str(data_root), split="trainval", target_types="category", download=False)
    test_ds = OxfordIIITPet(root=str(data_root), split="test", target_types="category", download=False)

    def _extract_split(dataset, indices):
        images, labels = [], []
        for idx in indices:
            pil_img, lbl = dataset[int(idx)]
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
            images.append(rgb)
            labels.append(int(lbl))
        return images, np.array(labels, dtype=np.int64)

    X_tr_raw, y_tr = _extract_split(trainval_ds, train_idx)
    X_va_raw, y_va = _extract_split(trainval_ds, val_idx)
    X_te_raw, y_te = _extract_split(test_ds, test_idx)
    return (X_tr_raw, y_tr), (X_va_raw, y_va), (X_te_raw, y_te)


# ==============================================================================
# 2. Preprocessing From Scratch
# ==============================================================================
def compute_histogram_scratch(channel_u8: np.ndarray, bins: int = 256) -> np.ndarray:
    scaled = np.clip(((channel_u8.astype(np.float32) / 256.0) * bins).astype(np.int64), 0, bins - 1)
    return np.bincount(scaled.ravel(), minlength=bins).astype(np.int64)


def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    pad = ksize // 2
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if img.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(img.astype(np.float32), pad_spec, mode="reflect")
    win = sliding_window_view(padded, (ksize, ksize), axis=(0, 1))
    out = win.mean(axis=(-1, -2))
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_filter_scratch(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()

    pad = ksize // 2
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if img.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(img.astype(np.float32), pad_spec, mode="reflect")
    win = sliding_window_view(padded, (ksize, ksize), axis=(0, 1))
    if img.ndim == 3:
        out = np.einsum("hwcij,ij->hwc", win, kernel)
    else:
        out = np.einsum("hwij,ij->hw", win, kernel)
    return np.clip(out, 0, 255).astype(np.uint8)


def median_filter_scratch(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    pad = ksize // 2
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if img.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(img, pad_spec, mode="reflect")
    win = sliding_window_view(padded, (ksize, ksize), axis=(0, 1))
    h, w = img.shape[:2]
    if img.ndim == 3:
        out = np.median(win.reshape(h, w, img.shape[2], ksize * ksize), axis=-1)
    else:
        out = np.median(win.reshape(h, w, ksize * ksize), axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def contrast_stretch_channel(ch: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    hist = compute_histogram_scratch(ch, bins=256)
    cdf = np.cumsum(hist) / float(ch.size)
    lo = int(np.searchsorted(cdf, low_pct / 100.0))
    hi = int(np.searchsorted(cdf, high_pct / 100.0))
    if hi <= lo:
        return ch.copy()
    stretched = (ch.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalise_channel(ch: np.ndarray) -> np.ndarray:
    hist = compute_histogram_scratch(ch, bins=256)
    cdf = np.cumsum(hist).astype(np.float32)
    cdf_nonzero = cdf[cdf > 0]
    cdf_min = cdf_nonzero[0] if len(cdf_nonzero) > 0 else 0.0
    denom = max(float(ch.size - cdf_min), 1.0)
    lut = np.clip(np.round((cdf - cdf_min) / denom * 255.0), 0, 255).astype(np.uint8)
    return lut[ch]


def apply_contrast_mode(img_rgb: np.ndarray, mode: str = "none") -> np.ndarray:
    if mode == "none":
        return img_rgb.copy()
    if mode == "stretch":
        fn = contrast_stretch_channel
    elif mode == "equalise":
        fn = histogram_equalise_channel
    else:
        raise ValueError(f"Unknown contrast mode: {mode}")
    return np.stack([fn(img_rgb[:, :, c]) for c in range(3)], axis=-1)


def intensity_normalise_per_image(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    return np.clip((arr - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)


def preprocess_image(
    img_rgb: np.ndarray,
    size: int = 128,
    filter_type: str = "none",
    contrast_type: str = "none",
    normalise: bool = False,
) -> np.ndarray:
    out = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    if filter_type == "mean":
        out = mean_filter(out, ksize=3)
    elif filter_type == "gaussian":
        out = gaussian_filter_scratch(out, ksize=5, sigma=1.0)
    elif filter_type == "median":
        out = median_filter_scratch(out, ksize=3)
    elif filter_type != "none":
        raise ValueError(f"Unknown filter_type: {filter_type}")

    out = apply_contrast_mode(out, mode=contrast_type)
    if normalise:
        out = intensity_normalise_per_image(out)
    return out


# ==============================================================================
# 3. Handcrafted Descriptors (Colour, Texture [LBP + GLCM], Gradients [HOG])
# ==============================================================================
def _moments_1d(vals: np.ndarray) -> np.ndarray:
    x = vals.astype(np.float64).ravel()
    mean = np.mean(x)
    diff = x - mean
    std = np.sqrt(np.mean(diff ** 2)) + 1e-8
    skew = np.mean((diff / std) ** 3)
    kurt = np.mean((diff / std) ** 4)
    return np.array([mean, std, skew, kurt], dtype=np.float32)

def encode_bovw_split(
    desc_list: list[np.ndarray], centers: np.ndarray, chunk_size: int = 50_000
) -> np.ndarray:
    V = centers.shape[0]
    n_imgs = len(desc_list)
    lengths = np.fromiter((len(d) for d in desc_list), dtype=np.int64, count=n_imgs)
    non_empty = [d for d in desc_list if len(d) > 0]
    if not non_empty:
        return np.zeros((n_imgs, V), dtype=np.float32)

    all_descs = np.vstack(non_empty).astype(np.float32, copy=False)
    img_ids = np.repeat(np.arange(n_imgs, dtype=np.int64), lengths)

    # Nearest centroid via ||x||^2 + ||c||^2 - 2 x @ c.T
    c_norm2 = np.sum(centers * centers, axis=1)[None, :]  # (1, V)
    c_T = centers.T  # (D, V)
    word_ids = np.empty(len(all_descs), dtype=np.int64)

    for start in range(0, len(all_descs), chunk_size):
        end = min(start + chunk_size, len(all_descs))
        chunk = all_descs[start:end]
        # Only -2*(chunk @ c_T) + c_norm2 is needed since ||x||^2 is constant across centroids
        scores = c_norm2 - 2.0 * (chunk @ c_T)
        word_ids[start:end] = np.argmin(scores, axis=1)

    flat_hist = np.bincount(img_ids * V + word_ids, minlength=n_imgs * V)
    hists = flat_hist.reshape(n_imgs, V).astype(np.float32)
    norms = np.linalg.norm(hists, axis=1, keepdims=True)
    return np.divide(hists, norms, out=np.zeros_like(hists), where=norms > 0)

def extract_colour_features(img_rgb: np.ndarray, rgb_bins: int = 16, hue_bins: int = 18) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    stacked = np.stack(
        [
            img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2],
            hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2],
        ],
        axis=0,
    ).reshape(6, -1).astype(np.float64)
    means = stacked.mean(axis=1, keepdims=True)
    diffs = stacked - means
    stds = np.sqrt(np.mean(diffs ** 2, axis=1, keepdims=True)) + 1e-8
    z = diffs / stds
    skews = np.mean(z ** 3, axis=1)
    kurts = np.mean(z ** 4, axis=1)
    moments_feat = np.column_stack([means[:, 0], stds[:, 0], skews, kurts]).ravel().astype(np.float32)

    feats = [moments_feat]
    for c in range(3):
        h = cv2.calcHist([img_rgb], [c], None, [rgb_bins], [0, 256]).ravel().astype(np.float32)
        h /= (h.sum() + 1e-8)
        feats.append(h)
    hue_hist = cv2.calcHist([hsv], [0], None, [hue_bins], [0, 180]).ravel().astype(np.float32)
    hue_hist /= (hue_hist.sum() + 1e-8)
    feats.append(hue_hist)
    return np.concatenate(feats).astype(np.float32)


_LBP8_CODE_TO_BIN: np.ndarray | None = None
_LBP_LUT_CACHE: dict[int, tuple[np.ndarray, int]] = {}
_LBP_GRID_CACHE: dict[tuple[int, int, int, int], tuple] = {}
_GLCM_WEIGHT_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_lbp8_lut() -> tuple[np.ndarray, int]:
    global _LBP8_CODE_TO_BIN
    if _LBP8_CODE_TO_BIN is None:
        lut = np.zeros(256, dtype=np.int32)
        uniform_id = 0
        for code in range(256):
            bits = [(code >> b) & 1 for b in range(8)]
            transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
            if transitions <= 2:
                lut[code] = uniform_id
                uniform_id += 1
            else:
                lut[code] = -1
        non_uniform_id = uniform_id
        lut[lut == -1] = non_uniform_id
        _LBP8_CODE_TO_BIN = lut
    num_bins = int(_LBP8_CODE_TO_BIN.max()) + 1
    return _LBP8_CODE_TO_BIN, num_bins


def _get_lbp_lut(n_points: int) -> tuple[np.ndarray, int]:
    if n_points == 8:
        return _get_lbp8_lut()
    cached = _LBP_LUT_CACHE.get(n_points)
    if cached is not None:
        return cached
    lut = np.zeros(1 << n_points, dtype=np.int32)
    uniform_id = 0
    for code in range(1 << n_points):
        bits = [(code >> b) & 1 for b in range(n_points)]
        transitions = sum(bits[i] != bits[(i + 1) % n_points] for i in range(n_points))
        if transitions <= 2:
            lut[code] = uniform_id
            uniform_id += 1
        else:
            lut[code] = -1
    non_uniform_id = uniform_id
    lut[lut == -1] = non_uniform_id
    res = (lut, non_uniform_id + 1)
    _LBP_LUT_CACHE[n_points] = res
    return res


def _get_lbp_grid(h: int, w: int, radius: int, n_points: int):
    key = (h, w, radius, n_points)
    cached = _LBP_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    pad = int(np.ceil(radius)) + 1
    padded_h = h + 2 * pad
    padded_w = w + 2 * pad
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)

    y0_list, x0_list, y1_list, x1_list = [], [], [], []
    w00_list, w01_list, w10_list, w11_list = [], [], [], []
    base_y = pad + np.arange(h, dtype=np.float32)[:, None]
    base_x = pad + np.arange(w, dtype=np.float32)[None, :]

    for theta in angles:
        dy = -radius * np.sin(theta)
        dx = radius * np.cos(theta)
        y = base_y + dy
        x = base_x + dx
        yf = np.floor(y)
        xf = np.floor(x)
        y0 = np.clip(yf.astype(np.int32), 0, padded_h - 1)
        x0 = np.clip(xf.astype(np.int32), 0, padded_w - 1)
        y1 = np.clip(y0 + 1, 0, padded_h - 1)
        x1 = np.clip(x0 + 1, 0, padded_w - 1)
        wy = (y - yf).astype(np.float32)
        wx = (x - xf).astype(np.float32)

        y0_list.append(y0)
        x0_list.append(x0)
        y1_list.append(y1)
        x1_list.append(x1)
        w00_list.append(((1.0 - wy) * (1.0 - wx)).astype(np.float32))
        w01_list.append(((1.0 - wy) * wx).astype(np.float32))
        w10_list.append((wy * (1.0 - wx)).astype(np.float32))
        w11_list.append((wy * wx).astype(np.float32))

    res = (
        pad,
        np.stack(y0_list, axis=0),
        np.stack(x0_list, axis=0),
        np.stack(y1_list, axis=0),
        np.stack(x1_list, axis=0),
        np.stack(w00_list, axis=0),
        np.stack(w01_list, axis=0),
        np.stack(w10_list, axis=0),
        np.stack(w11_list, axis=0),
    )
    _LBP_GRID_CACHE[key] = res
    return res


def _uniform_lbp_map(gray: np.ndarray, radius: int = 1, n_points: int = 8) -> tuple[np.ndarray, int]:
    h, w = gray.shape
    pad, y0, x0, y1, x1, w00, w01, w10, w11 = _get_lbp_grid(h, w, radius, n_points)
    padded = np.pad(gray.astype(np.float32), pad, mode="reflect")
    center = padded[pad:pad + h, pad:pad + w][None, :, :]

    neighbors = (
        w00 * padded[y0, x0]
        + w01 * padded[y0, x1]
        + w10 * padded[y1, x0]
        + w11 * padded[y1, x1]
    )
    bit_weights = (np.int32(1) << np.arange(n_points, dtype=np.int32))[:, None, None]
    codes = (((neighbors >= center).astype(np.int32)) * bit_weights).sum(axis=0)

    lut, num_bins = _get_lbp_lut(n_points)
    return lut[codes], num_bins


def _get_glcm_weights(levels: int):
    cached = _GLCM_WEIGHT_CACHE.get(levels)
    if cached is not None:
        return cached
    idx = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    diff_sq = (ii - jj) ** 2
    hom_w = 1.0 / (1.0 + diff_sq)
    res = (ii, jj, diff_sq, hom_w, ii * jj)
    _GLCM_WEIGHT_CACHE[levels] = res
    return res


def _glcm_stats_single(gray_q: np.ndarray, levels: int, d: int, angle_rad: float) -> np.ndarray:
    dr = int(np.round(-np.sin(angle_rad) * d))
    dc = int(np.round(np.cos(angle_rad) * d))
    h, w = gray_q.shape

    r0_start, r0_end = max(0, -dr), min(h, h - dr)
    c0_start, c0_end = max(0, -dc), min(w, w - dc)

    a = gray_q[r0_start:r0_end, c0_start:c0_end].ravel()
    b = gray_q[r0_start + dr:r0_end + dr, c0_start + dc:c0_end + dc].ravel()

    pair_idx = a * levels + b
    glcm = np.bincount(pair_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    glcm = glcm + glcm.T
    total = glcm.sum()
    if total > 0:
        glcm /= total

    ii, jj, diff_sq, hom_w, ii_jj = _get_glcm_weights(levels)

    contrast = np.sum(diff_sq * glcm)
    homogeneity = np.sum(hom_w * glcm)
    energy = np.sum(glcm ** 2)
    nz = glcm > 0
    entropy = -np.sum(glcm[nz] * np.log2(glcm[nz]))

    mu_i = np.sum(ii * glcm)
    mu_j = np.sum(jj * glcm)
    sig_i = np.sqrt(np.sum(((ii - mu_i) ** 2) * glcm)) + 1e-8
    sig_j = np.sqrt(np.sum(((jj - mu_j) ** 2) * glcm)) + 1e-8
    correlation = np.sum(((ii_jj - mu_i * jj - mu_j * ii + mu_i * mu_j) * glcm) / (sig_i * sig_j))

    return np.array([contrast, homogeneity, energy, correlation, entropy], dtype=np.float32)


def extract_texture_features(
    img_rgb: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
    grid_shape: tuple[int, int] = (4, 4),
    glcm_levels: int = 16,
    distances: tuple[int, ...] = (1, 3),
    angles_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lbp_map, n_bins = _uniform_lbp_map(gray, radius=radius, n_points=n_points)

    full_hist = np.bincount(lbp_map.ravel(), minlength=n_bins).astype(np.float32)
    full_hist /= (full_hist.sum() + 1e-8)

    gh, gw = grid_shape
    h, w = gray.shape
    grid_hists = []
    for r in range(gh):
        r0, r1 = int(r * h / gh), int((r + 1) * h / gh)
        for c in range(gw):
            c0, c1 = int(c * w / gw), int((c + 1) * w / gw)
            cell_hist = np.bincount(lbp_map[r0:r1, c0:c1].ravel(), minlength=n_bins).astype(np.float32)
            cell_hist /= (cell_hist.sum() + 1e-8)
            grid_hists.append(cell_hist)

    gray_q = np.clip((gray.astype(np.float32) * (glcm_levels / 256.0)), 0, glcm_levels - 1).astype(np.int32)
    glcm_feats = [
        _glcm_stats_single(gray_q, glcm_levels, d, np.deg2rad(deg))
        for d in distances
        for deg in angles_deg
    ]

    return np.concatenate([full_hist, *grid_hists, *glcm_feats]).astype(np.float32)


def extract_hog_features(
    img_rgb: np.ndarray,
    cell_size: int = 8,
    block_size: int = 2,
    n_bins: int = 9,
    pool_stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)

    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    h, w = gray.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    bin_width = 180.0 / n_bins

    cy_max = n_cells_y * cell_size
    cx_max = n_cells_x * cell_size
    mag_crop = mag[:cy_max, :cx_max].reshape(n_cells_y, cell_size, n_cells_x, cell_size, 1)
    ang_crop = ang[:cy_max, :cx_max].reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    b_idx = (np.floor(ang_crop / bin_width).astype(np.int32) % n_bins)[..., None]

    bin_mask = (b_idx == np.arange(n_bins, dtype=np.int32)).astype(np.float32)
    cell_hists = (mag_crop * bin_mask).sum(axis=(1, 3)).astype(np.float32)

    by = n_cells_y - block_size + 1
    bx = n_cells_x - block_size + 1
    block_windows = sliding_window_view(cell_hists, (block_size, block_size), axis=(0, 1))
    block_windows = np.moveaxis(block_windows, (-2, -1), (2, 3)).reshape(by * bx, -1)
    norms = np.sqrt(np.sum(block_windows ** 2, axis=1, keepdims=True) + 1e-6)
    full_hog = (block_windows / norms).ravel().astype(np.float32)

    py = n_cells_y // pool_stride
    px = n_cells_x // pool_stride
    pooled = (
        cell_hists[:py * pool_stride, :px * pool_stride, :]
        .reshape(py, pool_stride, px, pool_stride, n_bins)
        .mean(axis=(1, 3))
    )
    pooled_vec = pooled.ravel()
    pooled_vec = (pooled_vec / (np.linalg.norm(pooled_vec) + 1e-6)).astype(np.float32)
    return full_hog, pooled_vec


def extract_handcrafted_bundle(images_rgb: list[np.ndarray], img_size: int):
    colour_list, texture_list, hog_list, pooled_hog_list, all_hc_list = [], [], [], [], []
    n_total = len(images_rgb)
    t0 = time.perf_counter()
    for idx, im in enumerate(images_rgb, start=1):
        c_vec = extract_colour_features(im)
        t_vec = extract_texture_features(im)
        h_vec, p_vec = extract_hog_features(im)
        colour_list.append(c_vec)
        texture_list.append(t_vec)
        hog_list.append(h_vec)
        pooled_hog_list.append(p_vec)
        all_hc_list.append(np.concatenate([c_vec, t_vec, h_vec, p_vec]))
        if idx % 500 == 0 or idx == n_total:
            print(f"      handcrafted [{idx}/{n_total}] ({time.perf_counter() - t0:.1f}s)", flush=True)
    elapsed_per_img = (time.perf_counter() - t0) / max(n_total, 1)

    return {
        "colour": np.vstack(colour_list).astype(np.float32),
        "texture": np.vstack(texture_list).astype(np.float32),
        "hog": np.vstack(hog_list).astype(np.float32),
        "pooled_hog": np.vstack(pooled_hog_list).astype(np.float32),
        "handcrafted_all": np.vstack(all_hc_list).astype(np.float32),
        "time_per_image": elapsed_per_img,
        "resolution": f"{img_size}x{img_size}",
    }


# ==============================================================================
# 4. Pretrained Transformer Backbone & Bag of Visual Words (BoVW)
# ==============================================================================
def extract_backbone_embeddings(
    images,
    model_name: str = "vit_base_patch16_224",
    batch_size: int = 32,
    print_every: int = 10,
):
    n_imgs = len(images)
    t0 = time.perf_counter()

    if n_imgs == 0:
        print(f"      [{model_name}] 0 images to process.", flush=True)
        return np.empty((0, 768), dtype=np.float32), time.perf_counter() - t0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    n_batches = (n_imgs + batch_size - 1) // batch_size
    feats_list = []

    print(
        f"      [{model_name}] {n_imgs} images across {n_batches} batches on {device}...",
        flush=True,
    )

    with torch.inference_mode():
        for b_idx in range(n_batches):
            start = b_idx * batch_size
            end = min(start + batch_size, n_imgs)
            batch_tensors = []

            for img in images[start:end]:
                arr = np.asarray(img)
                if arr.ndim == 2:
                    rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                elif arr.shape[-1] == 4:
                    rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
                else:
                    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)

                batch_tensors.append(preprocess(Image.fromarray(rgb)))

            x_batch = torch.stack(batch_tensors, dim=0).to(device)
            batch_feats = model(x_batch).detach().cpu().numpy().astype(np.float32)
            feats_list.append(batch_feats)

            if (b_idx + 1) % print_every == 0 or (b_idx + 1) == n_batches:
                elapsed = time.perf_counter() - t0
                print(
                    f"      [{model_name}] batch {b_idx + 1}/{n_batches} ({end}/{n_imgs}) - {elapsed:.1f}s",
                    flush=True,
                )

    embeddings = np.concatenate(feats_list, axis=0)
    elapsed_total = time.perf_counter() - t0
    return embeddings, elapsed_total

def extract_sift_descriptors(img_rgb: np.ndarray, max_per_image: int | None = None, seed: int = 42) -> np.ndarray:
    resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    _, des = sift.detectAndCompute(gray, None)
    if des is None or len(des) == 0:
        return np.zeros((1, 128), dtype=np.float32)
    des = des.astype(np.float32)
    if max_per_image is not None and len(des) > max_per_image:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(des), size=max_per_image, replace=False)
        des = des[idx]
    return des


def fit_bovw_vocabulary(
    images,
    vocab_size: int,
    max_per_image: int = 200,
    seed: int = 42,
    precomputed_descriptors=None,
    max_fit_descriptors: int = 80_000,
) -> np.ndarray:
    """Fit a visual word codebook using MiniBatchKMeans on SIFT descriptors."""
    if precomputed_descriptors is not None:
        desc_list = precomputed_descriptors
    else:
        desc_list = [
            extract_sift_descriptors(im, max_per_image=max_per_image, seed=seed + i)
            for i, im in enumerate(images)
        ]

    non_empty = [
        np.asarray(d, dtype=np.float32)
        for d in desc_list
        if d is not None and len(d) > 0
    ]
    if not non_empty:
        return np.zeros((vocab_size, 128), dtype=np.float32)

    pooled = np.vstack(non_empty)
    if len(pooled) > max_fit_descriptors:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pooled), size=max_fit_descriptors, replace=False)
        fit_data = pooled[idx]
    else:
        fit_data = pooled

    n_samples = len(fit_data)
    n_clusters = min(vocab_size, n_samples)

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=min(4096, n_samples),
        max_iter=100,
        n_init=3,
        random_state=seed,
    )
    kmeans.fit(fit_data)
    centers = kmeans.cluster_centers_.astype(np.float32, copy=False)

    # Pad with zeros only in the rare edge case where total descriptors < vocab_size
    if centers.shape[0] < vocab_size:
        pad = np.zeros((vocab_size - centers.shape[0], centers.shape[1]), dtype=np.float32)
        centers = np.vstack([centers, pad])

    return centers


def encode_bovw_histograms(
    images,
    centers: np.ndarray,
    max_per_image: int = 200,
    seed: int = 42,
    chunk_size: int = 50_000,
):
    """Encode images into L2-normalized BoVW histograms and return (hists, per_img_times)."""
    centers = np.asarray(centers, dtype=np.float32)
    vocab_size = centers.shape[0]
    n_imgs = len(images)
    per_img_times = np.zeros(n_imgs, dtype=np.float64)
    per_img_descs = []

    for i, im in enumerate(images):
        t0 = time.perf_counter()
        desc = extract_sift_descriptors(im, max_per_image=max_per_image, seed=seed + i)
        per_img_times[i] = time.perf_counter() - t0
        if desc is not None and len(desc) > 0:
            per_img_descs.append(np.asarray(desc, dtype=np.float32))
        else:
            per_img_descs.append(np.empty((0, centers.shape[1]), dtype=np.float32))

    lengths = np.fromiter((len(d) for d in per_img_descs), dtype=np.int64, count=n_imgs)
    total_descs = int(lengths.sum())

    if total_descs == 0 or vocab_size == 0:
        return np.zeros((n_imgs, vocab_size), dtype=np.float32), per_img_times

    all_descs = np.vstack([d for d in per_img_descs if len(d) > 0])
    img_ids = np.repeat(np.arange(n_imgs, dtype=np.int64), lengths)

    # Nearest centroid via ||x||^2 - 2 x @ c^T + ||c||^2 (||x||^2 is shared across centroids)
    x_norm2 = np.sum(all_descs * all_descs, axis=1, dtype=np.float32)
    c_norm2 = np.sum(centers * centers, axis=1, dtype=np.float32)[None, :]
    c_T = centers.T
    word_ids = np.empty(total_descs, dtype=np.int64)

    for start in range(0, total_descs, chunk_size):
        end = min(start + chunk_size, total_descs)
        dist2 = x_norm2[start:end, None] + c_norm2 - 2.0 * (all_descs[start:end] @ c_T)
        word_ids[start:end] = np.argmin(dist2, axis=1)

    flat_hist = np.bincount(img_ids * vocab_size + word_ids, minlength=n_imgs * vocab_size)
    hists = flat_hist.reshape(n_imgs, vocab_size).astype(np.float32)

    norms = np.linalg.norm(hists, axis=1, keepdims=True)
    hists = np.divide(hists, norms, out=np.zeros_like(hists), where=norms > 0)

    return hists, per_img_times

# ==============================================================================
# 5. mRMR & Vectorised NumPy 1-NN / K-NN
# ==============================================================================
def standardise_fit_transform(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
    )


def select_features_mrmr(X_train: np.ndarray, y_train: np.ndarray, k: int) -> tuple[list[int], float]:
    mrmr_classif = import_module("mrmr").mrmr_classif
    k_eff = min(k, X_train.shape[1])
    df_X = pd.DataFrame(X_train, columns=[f"f_{i}" for i in range(X_train.shape[1])])
    df_y = pd.Series(y_train)
    t0 = time.perf_counter()
    selected_names = mrmr_classif(X=df_X, y=df_y, K=k_eff, show_progress=False)
    elapsed = time.perf_counter() - t0
    return [int(name.split("_")[1]) for name in selected_names], elapsed


def compute_pairwise_distances(X_query: np.ndarray, X_train: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    if metric == "euclidean":
        q_sq = np.sum(X_query ** 2, axis=1, keepdims=True)
        t_sq = np.sum(X_train ** 2, axis=1, keepdims=True).T
        d2 = np.maximum(q_sq + t_sq - 2.0 * (X_query @ X_train.T), 0.0)
        return np.sqrt(d2)
    elif metric == "cosine":
        q_norm = np.linalg.norm(X_query, axis=1, keepdims=True) + 1e-8
        t_norm = np.linalg.norm(X_train, axis=1, keepdims=True).T + 1e-8
        sim = (X_query @ X_train.T) / (q_norm * t_norm)
        return np.clip(1.0 - sim, 0.0, 2.0)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")


def predict_knn_numpy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    k: int = 1,
    metric: str = "euclidean",
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    dists = compute_pairwise_distances(X_eval, X_train, metric=metric)
    nn_order = np.argsort(dists, axis=1)[:, :k]
    neighbor_labels = y_train[nn_order]

    preds = np.empty(len(X_eval), dtype=y_train.dtype)
    for i in range(len(X_eval)):
        lbls = neighbor_labels[i]
        unique_lbls, counts = np.unique(lbls, return_counts=True)
        tied_lbls = unique_lbls[counts == counts.max()]
        if len(tied_lbls) == 1:
            preds[i] = tied_lbls[0]
        else:
            for cand in lbls:
                if cand in tied_lbls:
                    preds[i] = cand
                    break
    pred_time_per_img = (time.perf_counter() - t0) / max(len(X_eval), 1)
    return preds, pred_time_per_img


def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 37) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


# ==============================================================================
# 6. Feature Dictionary, Caching & Full Milestone 1 Runner
# ==============================================================================
def build_feature_dictionary(
    method_blocks: list[tuple[str, int, str, str, str]],
    preprocessing_desc: str,
) -> list[dict]:
    """Each tuple: (method_name, dim, prefix, how_computed, resolution)."""
    dictionary = []
    col_idx = 0
    for method_name, dim, prefix, how_computed, res in method_blocks:
        for i in range(dim):
            dictionary.append({
                "index": col_idx,
                "name": f"{prefix}_{i}",
                "method": method_name,
                "how_computed": how_computed,
                "preprocessing": preprocessing_desc,
                "resolution": res,
            })
            col_idx += 1
    return dictionary


def save_csv(rows: list[dict], out_path: Path):
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def select_mrmr_fast(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_features: int,
    candidate_pool: int = 500,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Fast vectorized mRMR using correlation with target (relevance)
    and pairwise feature correlation (redundancy) on a pre-filtered candidate pool.
    Returns indices into the original columns of X_train.
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64).ravel()
    n_samples, n_features = X.shape

    if n_features == 0 or k_features <= 0:
        return np.empty(0, dtype=np.int64)

    k = min(k_features, n_features)

    # 1. Center & standardize columns for fast correlation via dot products
    X_centered = X - X.mean(axis=0, keepdims=True)
    X_std = np.linalg.norm(X_centered, axis=0)
    valid_cols = X_std > eps

    if not np.any(valid_cols):
        return np.arange(k, dtype=np.int64)

    orig_indices = np.flatnonzero(valid_cols)
    X_norm = X_centered[:, valid_cols] / X_std[None, valid_cols]

    y_centered = y - y.mean()
    y_std = np.linalg.norm(y_centered)
    if y_std <= eps:
        return orig_indices[:k]
    y_norm = y_centered / y_std

    # 2. Relevance: |corr(f_j, y)| for every valid feature
    relevance = np.abs(X_norm.T @ y_norm)  # shape: (n_valid,)

    # 3. Pre-filter top `candidate_pool` features by relevance
    pool_size = min(len(relevance), max(candidate_pool, k))
    pool_local_idx = np.argpartition(relevance, -pool_size)[-pool_size:]
    # Sort pool by relevance descending for deterministic tie-breaking
    pool_local_idx = pool_local_idx[np.argsort(-relevance[pool_local_idx])]

    X_pool = X_norm[:, pool_local_idx]        # (N, P)
    rel_pool = relevance[pool_local_idx]      # (P,)
    orig_pool = orig_indices[pool_local_idx]  # (P,)

    # 4. Pairwise redundancy matrix across the candidate pool: |corr(f_i, f_j)|
    redundancy_mat = np.abs(X_pool.T @ X_pool)  # (P, P)
    np.fill_diagonal(redundancy_mat, 0.0)

    # Greedy mRMR selection over the P pool items
    selected_pos = []
    remaining_mask = np.ones(pool_size, dtype=bool)
    redundancy_sum = np.zeros(pool_size, dtype=np.float64)

    # First feature: highest relevance
    first = int(np.argmax(rel_pool))
    selected_pos.append(first)
    remaining_mask[first] = False
    redundancy_sum += redundancy_mat[first]

    for step in range(1, k):
        # Average redundancy with already-selected features
        avg_red = redundancy_sum / step
        # mRMR score: relevance - redundancy (safe against near-zero avg_red)
        scores = np.where(remaining_mask, rel_pool - avg_red, -np.inf)
        next_pos = int(np.argmax(scores))

        if not np.isfinite(scores[next_pos]):
            break

        selected_pos.append(next_pos)
        remaining_mask[next_pos] = False
        redundancy_sum += redundancy_mat[next_pos]

    return orig_pool[np.array(selected_pos, dtype=np.int64)]

def run_milestone1(
    data_root: Path,
    splits_dir: Path,
    features_dir: Path,
    results_dir: Path,
    backbone_name: str = "vit_base_patch16_224",
    max_per_split: int | None = None,
    seed: int = 42,
):
    run_t0 = time.perf_counter()
    features_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading dataset splits (max_per_split={max_per_split})...", flush=True)
    t0 = time.perf_counter()
    (X_tr_raw, y_tr), (X_va_raw, y_va), (X_te_raw, y_te) = load_dataset_splits(
        data_root=data_root, splits_dir=splits_dir, max_per_split=max_per_split
    )
    print(
        f"      Loaded train={len(X_tr_raw)}, val={len(X_va_raw)}, test={len(X_te_raw)} "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    # --- Table 1.1: One preprocessing change at a time (handcrafted + 1-NN) ---
    print("[2/7] Running Table 1.1 preprocessing sweep...", flush=True)
    prep_configs = [
        ("baseline_resize_128", dict(size=128, filter_type="none", contrast_type="none", normalise=False)),
        ("filter_mean_3x3", dict(size=128, filter_type="mean", contrast_type="none", normalise=False)),
        ("filter_gaussian_5x5", dict(size=128, filter_type="gaussian", contrast_type="none", normalise=False)),
        ("filter_median_3x3", dict(size=128, filter_type="median", contrast_type="none", normalise=False)),
        ("contrast_stretch", dict(size=128, filter_type="none", contrast_type="stretch", normalise=False)),
        ("contrast_equalise", dict(size=128, filter_type="none", contrast_type="equalise", normalise=False)),
        ("normalise_per_image", dict(size=128, filter_type="none", contrast_type="none", normalise=True)),
        ("resize_96x96", dict(size=96, filter_type="none", contrast_type="none", normalise=False)),
        ("resize_64x64", dict(size=64, filter_type="none", contrast_type="none", normalise=False)),
    ]

    table_1_1 = []
    best_prep_name = "baseline_resize_128"
    best_prep_kwargs = prep_configs[0][1]
    best_prep_val_acc = -1.0

    for idx_cfg, (cfg_name, cfg_kw) in enumerate(prep_configs, start=1):
        cfg_t0 = time.perf_counter()
        print(f"      [{idx_cfg}/{len(prep_configs)}] {cfg_name}...", flush=True)
        tr_p = [preprocess_image(im, **cfg_kw) for im in X_tr_raw]
        va_p = [preprocess_image(im, **cfg_kw) for im in X_va_raw]

        hc_tr = extract_handcrafted_bundle(tr_p, cfg_kw["size"])
        hc_va = extract_handcrafted_bundle(va_p, cfg_kw["size"])

        Xtr_s, Xva_s, _ = standardise_fit_transform(
            hc_tr["handcrafted_all"], hc_va["handcrafted_all"], hc_va["handcrafted_all"]
        )
        preds_va, _ = predict_knn_numpy(Xtr_s, y_tr, Xva_s, k=1, metric="euclidean")
        val_acc = accuracy_score_np(y_va, preds_va)

        table_1_1.append({
            "config": cfg_name,
            "val_acc_1nn": round(val_acc, 4),
            "feature_count": int(hc_tr["handcrafted_all"].shape[1]),
            "time_per_image_s": round(hc_tr["time_per_image"], 5),
        })
        if val_acc > best_prep_val_acc:
            best_prep_val_acc = val_acc
            best_prep_name = cfg_name
            best_prep_kwargs = cfg_kw

        print(
            f"      Done {cfg_name} in {time.perf_counter() - cfg_t0:.2f}s (val_acc={val_acc:.4f})",
            flush=True,
        )

    save_csv(table_1_1, results_dir / "table_1_1_preprocessing.csv")
    print(f"      Best preprocessing: {best_prep_name} (val_acc={best_prep_val_acc:.4f})", flush=True)
    base_size = best_prep_kwargs["size"]
    prep_desc = json.dumps(best_prep_kwargs)

    X_tr_p = [preprocess_image(im, **best_prep_kwargs) for im in X_tr_raw]
    X_va_p = [preprocess_image(im, **best_prep_kwargs) for im in X_va_raw]
    X_te_p = [preprocess_image(im, **best_prep_kwargs) for im in X_te_raw]

    # --- Method 1: Handcrafted ---
    print("[3/7] Extracting handcrafted features (train/val/test)...", flush=True)
    t0 = time.perf_counter()
    hc_tr = extract_handcrafted_bundle(X_tr_p, base_size)
    hc_va = extract_handcrafted_bundle(X_va_p, base_size)
    hc_te = extract_handcrafted_bundle(X_te_p, base_size)
    print(f"      Handcrafted features done in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Method 2: Pretrained Transformer Backbone ---
    print(f"[4/7] Extracting backbone embeddings ({backbone_name})...", flush=True)
    t0 = time.perf_counter()
    bb_tr, bb_t_tr = extract_backbone_embeddings(X_tr_raw, model_name=backbone_name)
    bb_va, _ = extract_backbone_embeddings(X_va_raw, model_name=backbone_name)
    bb_te, _ = extract_backbone_embeddings(X_te_raw, model_name=backbone_name)
    print(f"      Backbone embeddings done in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Method 3: BoVW (vocabulary size selected on VAL from {100, 200, 500}) ---
    print("[5/7] Fitting and encoding BoVW vocabularies (100, 200, 500)...", flush=True)
    train_sift_samples = [
        extract_sift_descriptors(im, max_per_image=200, seed=seed + i)
        for i, im in enumerate(X_tr_raw)
    ]
    best_vocab = 200
    best_bovw_val_acc = -1.0
    bovw_cache = {}
    for v_size in (100, 200, 500):
        vt0 = time.perf_counter()
        print(f"      BoVW vocab_size={v_size}...", flush=True)
        centers = fit_bovw_vocabulary(
            X_tr_raw,
            vocab_size=v_size,
            max_per_image=200,
            seed=seed,
            precomputed_descriptors=train_sift_samples,
        )
        b_tr, b_t_tr = encode_bovw_histograms(X_tr_raw, centers)
        b_va, _ = encode_bovw_histograms(X_va_raw, centers)
        b_te, _ = encode_bovw_histograms(X_te_raw, centers)
        bovw_cache[v_size] = (b_tr, b_va, b_te, b_t_tr)

        Xtr_s, Xva_s, _ = standardise_fit_transform(b_tr, b_va, b_va)
        preds_va, _ = predict_knn_numpy(Xtr_s, y_tr, Xva_s, k=1, metric="euclidean")
        acc = accuracy_score_np(y_va, preds_va)
        print(
            f"      Done vocab_size={v_size} in {time.perf_counter() - vt0:.2f}s (val_acc={acc:.4f})",
            flush=True,
        )
        if acc > best_bovw_val_acc:
            best_bovw_val_acc = acc
            best_vocab = v_size

    bovw_tr, bovw_va, bovw_te, bovw_t_tr = bovw_cache[best_vocab]
    print(f"      Selected best BoVW vocabulary: {best_vocab} (val_acc={best_bovw_val_acc:.4f})", flush=True)

    # --- Save cached feature matrices & JSON dictionary ---
    print("[6/7] Saving feature matrices and feature_dictionary.json...", flush=True)
    t0 = time.perf_counter()
    feature_sets_tr = {
        "colour": hc_tr["colour"],
        "lbp": hc_tr["texture"][:, : hc_tr["texture"].shape[1] - 40],
        "glcm": hc_tr["texture"][:, hc_tr["texture"].shape[1] - 40 :],
        "texture": hc_tr["texture"],
        "hog": hc_tr["hog"],
        "pooled_hog": hc_tr["pooled_hog"],
        "handcrafted_all": hc_tr["handcrafted_all"],
        "backbone": bb_tr,
        "bovw": bovw_tr,
    }
    feature_sets_va = {
        "colour": hc_va["colour"],
        "lbp": hc_va["texture"][:, : hc_va["texture"].shape[1] - 40],
        "glcm": hc_va["texture"][:, hc_va["texture"].shape[1] - 40 :],
        "texture": hc_va["texture"],
        "hog": hc_va["hog"],
        "pooled_hog": hc_va["pooled_hog"],
        "handcrafted_all": hc_va["handcrafted_all"],
        "backbone": bb_va,
        "bovw": bovw_va,
    }
    feature_sets_te = {
        "colour": hc_te["colour"],
        "lbp": hc_te["texture"][:, : hc_te["texture"].shape[1] - 40],
        "glcm": hc_te["texture"][:, hc_te["texture"].shape[1] - 40 :],
        "texture": hc_te["texture"],
        "hog": hc_te["hog"],
        "pooled_hog": hc_te["pooled_hog"],
        "handcrafted_all": hc_te["handcrafted_all"],
        "backbone": bb_te,
        "bovw": bovw_te,
    }

    all_tr = np.hstack([hc_tr["handcrafted_all"], bb_tr, bovw_tr]).astype(np.float32)
    all_va = np.hstack([hc_va["handcrafted_all"], bb_va, bovw_va]).astype(np.float32)
    all_te = np.hstack([hc_te["handcrafted_all"], bb_te, bovw_te]).astype(np.float32)
    feature_sets_tr["ALL"] = all_tr
    feature_sets_va["ALL"] = all_va
    feature_sets_te["ALL"] = all_te

    for name in feature_sets_tr:
        np.save(features_dir / f"{name}_train.npy", feature_sets_tr[name])
        np.save(features_dir / f"{name}_val.npy", feature_sets_va[name])
        np.save(features_dir / f"{name}_test.npy", feature_sets_te[name])

    np.save(features_dir / "y_train.npy", y_tr)
    np.save(features_dir / "y_val.npy", y_va)
    np.save(features_dir / "y_test.npy", y_te)

    feat_dict = build_feature_dictionary(
        method_blocks=[
            ("handcrafted_colour", hc_tr["colour"].shape[1], "col", "RGB/HSV moments + RGB & Hue histograms", f"{base_size}x{base_size}"),
            ("handcrafted_texture", hc_tr["texture"].shape[1], "tex", "Uniform LBP full/grid + GLCM stats", f"{base_size}x{base_size}"),
            ("handcrafted_hog", hc_tr["hog"].shape[1], "hog", "Block-normalised HOG", f"{base_size}x{base_size}"),
            ("handcrafted_pooled_hog", hc_tr["pooled_hog"].shape[1], "phog", "Spatially pooled HOG", f"{base_size}x{base_size}"),
            ("backbone", bb_tr.shape[1], f"{backbone_name}", f"Frozen {backbone_name} embedding", "224x224"),
            ("bovw", bovw_tr.shape[1], f"bovw_k{best_vocab}", f"SIFT k-means (V={best_vocab}) L1 histogram", "224x224"),
        ],
        preprocessing_desc=prep_desc,
    )
    with open(features_dir / "feature_dictionary.json", "w", encoding="utf-8") as f:
        json.dump(feat_dict, f, indent=2)
    print(f"      Saved features and dictionary in {time.perf_counter() - t0:.2f}s", flush=True)

    # --- Table 1.3 & Table 1.2: K-NN Grid Search & Feature Set Evaluation ---
    print("[7/7] Evaluating feature sets, K-NN grid, mRMR, and cost tables...", flush=True)
    t0 = time.perf_counter()
    table_1_3 = []
    table_1_2 = []
    chosen_knn_per_set = {}
    hw_name = "cuda" if torch.cuda.is_available() else "cpu"
    cost_rows = [
        {"component": "handcrafted_all", "extraction_time_s_per_img": round(hc_tr["time_per_image"], 5), "selection_time_s": "", "prediction_time_s_per_img": "", "memory_mb_train": round(hc_tr["handcrafted_all"].nbytes / 1e6, 2), "hardware": hw_name},
        {"component": f"backbone_{backbone_name}", "extraction_time_s_per_img": round(bb_t_tr, 5), "selection_time_s": "", "prediction_time_s_per_img": "", "memory_mb_train": round(bb_tr.nbytes / 1e6, 2), "hardware": hw_name},
        {"component": f"bovw_v{best_vocab}", "extraction_time_s_per_img": round(float(np.mean(bovw_t_tr)), 5), "selection_time_s": "", "prediction_time_s_per_img": "", "memory_mb_train": round(bovw_tr.nbytes / 1e6, 2), "hardware": hw_name},
    ]

    for idx_fs, fs_name in enumerate(feature_sets_tr, start=1):
        print(f"      K-NN eval [{idx_fs}/{len(feature_sets_tr)}] {fs_name}...", flush=True)
        Xtr_s, Xva_s, Xte_s = standardise_fit_transform(
            feature_sets_tr[fs_name], feature_sets_va[fs_name], feature_sets_te[fs_name]
        )

        # 1-NN (Euclidean)
        p1_va, _ = predict_knn_numpy(Xtr_s, y_tr, Xva_s, k=1, metric="euclidean")
        p1_te, _ = predict_knn_numpy(Xtr_s, y_tr, Xte_s, k=1, metric="euclidean")
        acc1_va = accuracy_score_np(y_va, p1_va)
        acc1_te = accuracy_score_np(y_te, p1_te)
        f1_1_va = macro_f1_np(y_va, p1_va)
        f1_1_te = macro_f1_np(y_te, p1_te)

        # Grid search over K in {3, 5, 9, 15} and distance in {euclidean, cosine}
        best_k, best_metric, best_val_acc = 3, "euclidean", -1.0
        best_va_preds = None
        for k_val in (3, 5, 9, 15):
            for metric in ("euclidean", "cosine"):
                pk_va, pred_t = predict_knn_numpy(Xtr_s, y_tr, Xva_s, k=k_val, metric=metric)
                acc_k = accuracy_score_np(y_va, pk_va)
                table_1_3.append({
                    "feature_set": fs_name,
                    "k": k_val,
                    "metric": metric,
                    "val_acc": round(acc_k, 4),
                    "chosen": False,
                })
                if fs_name == "ALL":
                    cost_rows.append({
                        "component": f"knn_ALL_k{k_val}_{metric}",
                        "extraction_time_s_per_img": "",
                        "selection_time_s": "",
                        "prediction_time_s_per_img": round(pred_t, 6),
                        "memory_mb_train": round(Xtr_s.nbytes / 1e6, 2),
                        "hardware": hw_name,
                    })
                if acc_k > best_val_acc:
                    best_val_acc = acc_k
                    best_k = k_val
                    best_metric = metric
                    best_va_preds = pk_va

        for row in table_1_3:
            if row["feature_set"] == fs_name and row["k"] == best_k and row["metric"] == best_metric:
                row["chosen"] = True

        chosen_knn_per_set[fs_name] = (best_k, best_metric)
        pk_te_best, _ = predict_knn_numpy(Xtr_s, y_tr, Xte_s, k=best_k, metric=best_metric)
        acc_k_te = accuracy_score_np(y_te, pk_te_best)

        table_1_2.append({
            "feature_set": fs_name,
            "feature_count": int(Xtr_s.shape[1]),
            "1nn_val_acc": round(acc1_va, 4),
            "1nn_val_f1": round(f1_1_va, 4),
            "1nn_test_acc": round(acc1_te, 4),
            "1nn_test_f1": round(f1_1_te, 4),
            "knn_chosen": f"K={best_k},{best_metric}",
            "knn_val_acc": round(best_val_acc, 4),
            "knn_val_f1": round(macro_f1_np(y_va, best_va_preds), 4),
            "knn_test_acc": round(acc_k_te, 4),
            "knn_test_f1": round(macro_f1_np(y_te, pk_te_best), 4),
        })

    # --- Table 1.4: mRMR Feature Selection on ALL ---
    table_1_4 = []
    k_all, metric_all = chosen_knn_per_set["ALL"]
    mrmr_ks = (20, 50, 100)
    mrmr_pool_t0 = time.perf_counter()
    full_mrmr_idx = select_mrmr_fast(
        all_tr,
        y_tr,
        k_features=max(mrmr_ks),
        candidate_pool=500,
    )
    pool_sel_time = time.perf_counter() - mrmr_pool_t0

    for k_feat in mrmr_ks:
        mt0 = time.perf_counter()
        print(f"      Running mRMR k_features={k_feat} on ALL...", flush=True)
        sel_idx = full_mrmr_idx[:k_feat].tolist()
        sel_time = pool_sel_time * (k_feat / max(mrmr_ks))
        Xtr_sel, Xva_sel, Xte_sel = standardise_fit_transform(
            all_tr[:, sel_idx], all_va[:, sel_idx], all_te[:, sel_idx]
        )
        p_va, _ = predict_knn_numpy(Xtr_sel, y_tr, Xva_sel, k=k_all, metric=metric_all)
        p_te, _ = predict_knn_numpy(Xtr_sel, y_tr, Xte_sel, k=k_all, metric=metric_all)
        val_acc_mrmr = accuracy_score_np(y_va, p_va)
        test_acc_mrmr = accuracy_score_np(y_te, p_te)
        step_elapsed = time.perf_counter() - mt0
        print(
            f"      Done mRMR k_features={k_feat} in {step_elapsed:.2f}s "
            f"(val_acc={val_acc_mrmr:.4f}, test_acc={test_acc_mrmr:.4f})",
            flush=True,
        )
        table_1_4.append({
            "k_features": k_feat,
            "knn_setting": f"K={k_all},{metric_all}",
            "val_acc": round(val_acc_mrmr, 4),
            "test_acc": round(test_acc_mrmr, 4),
            "selection_time_s": round(sel_time, 4),
            "selected_indices": json.dumps(sel_idx),
        })
        cost_rows.append({
            "component": f"mrmr_k{k_feat}",
            "extraction_time_s_per_img": "",
            "selection_time_s": round(sel_time, 4),
            "prediction_time_s_per_img": "",
            "memory_mb_train": round(Xtr_sel.nbytes / 1e6, 2),
            "hardware": hw_name,
        })

    save_csv(table_1_2, results_dir / "table_1_2_feature_sets.csv")
    save_csv(table_1_3, results_dir / "table_1_3_knn_grid.csv")
    save_csv(table_1_4, results_dir / "table_1_4_mrmr.csv")
    save_csv(cost_rows, results_dir / "table_1_5_cost.csv")
    print(f"      Evaluations and CSVs done in {time.perf_counter() - t0:.2f}s", flush=True)

    print(f"Milestone 1 completed in {time.perf_counter() - run_t0:.2f}s.", flush=True)
    print(f"Chosen preprocessing: {best_prep_name} (VAL 1-NN acc={best_prep_val_acc:.4f})", flush=True)
    print(f"Chosen BoVW vocabulary size: {best_vocab} (VAL 1-NN acc={best_bovw_val_acc:.4f})", flush=True)
    print(f"Saved matrices & dictionary to: {features_dir}", flush=True)
    print(f"Saved tables to: {results_dir}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSE480 Milestone 1 Pipeline")
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("./splits"))
    parser.add_argument("--features-dir", type=Path, default=Path("./features"))
    parser.add_argument("--results-dir", type=Path, default=Path("./results"))
    parser.add_argument("--backbone", type=str, default="vit_base_patch16_224")
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_milestone1(
        data_root=args.data_root,
        splits_dir=args.splits_dir,
        features_dir=args.features_dir,
        results_dir=args.results_dir,
        backbone_name=args.backbone,
        max_per_split=args.max_per_split,
        seed=args.seed,
    )
