"""Image storage helpers and perceptual-hash deduplication."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def square_resize(img: Image.Image, size: int, resample=Image.BICUBIC) -> Image.Image:
    """Resize the shorter side to `size`, then centre-crop to size x size."""
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    img = img.resize((nw, nh), resample)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


def load_rgb(path: str | Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(square_resize(im.convert("RGB"), size), dtype=np.uint8)


def load_mask(path: str | Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return (np.asarray(square_resize(im.convert("L"), size, Image.NEAREST)) > 127).astype(np.uint8)


def open_array(path: str | Path, n: int, size: int, channels: int = 3) -> np.memmap:
    shape = (n, size, size, channels) if channels > 1 else (n, size, size)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(str(path), mode="w+", dtype=np.uint8, shape=shape)


def phash_array(arr: np.ndarray, batch: int = 512) -> np.ndarray:
    """64-bit perceptual hashes (imagehash.phash) for an (N,H,W,3) uint8 array."""
    import imagehash
    out = np.zeros(len(arr), dtype=np.uint64)
    for i in range(len(arr)):
        h = imagehash.phash(Image.fromarray(np.asarray(arr[i])))
        out[i] = np.uint64(int(str(h), 16))
    return out


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    m1, m2, m4 = np.uint64(0x5555555555555555), np.uint64(0x3333333333333333), np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    x = x - ((x >> np.uint64(1)) & m1)
    x = (x & m2) + ((x >> np.uint64(2)) & m2)
    x = (x + (x >> np.uint64(4))) & m4
    return ((x * h01) >> np.uint64(56)).astype(np.int64)


def min_hamming(query: np.ndarray, ref: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For each query hash, the minimum Hamming distance to any ref hash and its argmin."""
    best = np.full(len(query), 65, dtype=np.int64)
    arg = np.full(len(query), -1, dtype=np.int64)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk, None]
        d = _popcount64(np.bitwise_xor(q, ref[None, :]))
        best[i:i + chunk] = d.min(1)
        arg[i:i + chunk] = d.argmin(1)
    return best, arg


def thumb(arr_img: np.ndarray, size: int = 32) -> np.ndarray:
    g = np.asarray(Image.fromarray(np.asarray(arr_img)).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    g = g - g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def confirm_duplicate(a: np.ndarray, b: np.ndarray, min_corr: float) -> bool:
    """Pixel-level confirmation of a pHash candidate: correlation of 32x32 grey thumbnails."""
    return float((thumb(a) * thumb(b)).sum()) >= min_corr
