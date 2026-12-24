"""Three ways to tell flood water from dry land in a radar picture: a threshold, a before-and-after rule, and a small U-Net."""

from __future__ import annotations

import numpy as np

CHANNELS = ("VV now", "VH now", "VV drop", "VH drop", "height above the valley floor", "slope")


def smooth(v, size=3):
    """Average over neighbours, ignoring missing ground. Takes the graininess out of a radar picture."""
    from scipy.ndimage import uniform_filter

    ok = np.isfinite(v)
    a, b = uniform_filter(np.where(ok, v, 0).astype(np.float32), size), uniform_filter(ok.astype(np.float32), size)
    return np.where(b > 0.3, a / np.maximum(b, 0.3), np.nan).astype(np.float32)


def relief(height):
    """Height above the lowest ground within 1 km, and slope in metres per metre, from heights on the 20 m grid."""
    from scipy.ndimage import gaussian_filter, minimum_filter

    h = gaussian_filter(height.astype(np.float32), 1.5)
    floor = gaussian_filter(minimum_filter(h[::5, ::5], 21), 3)
    floor = np.repeat(np.repeat(floor, 5, 0), 5, 1)[: h.shape[0], : h.shape[1]]
    dy, dx = np.gradient(h, 20.0)
    return np.maximum(h - floor, 0), np.hypot(dx, dy)


def stack(now, usual, height):
    """The six layers the U-Net looks at, each scaled to about one. Missing ground is zero."""
    above, slope = relief(height)
    x = np.stack([(now[0] + 11) / 5, (now[1] + 18) / 5, (usual[0] - now[0]) / 5, (usual[1] - now[1]) / 5, np.minimum(above, 40) / 10 - 1, np.minimum(slope, 0.3) * 10 - 0.3])
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


def otsu(v):
    """The brightness that best splits a picture into two groups (Otsu 1979)."""
    v = v[np.isfinite(v)]
    n, edge = np.histogram(v, 256, (-30, 5))
    mid = (edge[1:] + edge[:-1]) / 2
    w = np.cumsum(n)
    m = np.cumsum(n * mid)
    with np.errstate(all="ignore"):
        between = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return float(mid[np.nanargmax(between)])


def tidy(mask, least=25):
    """Drop patches smaller than ``least`` cells (25 cells is one hectare)."""
    from scipy.ndimage import label

    lab, n = label(mask, np.ones((3, 3)))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    return size[lab] >= least


def rule(now, usual, below, drop, size=5):
    """Water where the smoothed picture is darker than ``below`` and at least ``drop`` decibels darker than usual."""
    v = smooth(now[0], size)
    with np.errstate(invalid="ignore"):
        return (v < below) & (smooth(usual[0], size) - v > drop)


OPEN_WATER = -16.0  # decibels: the level that the darkness threshold settled on in the first test


def often_wet(usual, land, seen, least=25):
    """Ground that looks like open water in the pictures from other years, and is not a mapped river or lake. The map looks for change, so it can miss water there."""
    with np.errstate(invalid="ignore"):
        return tidy((smooth(usual[0], 5) < OPEN_WATER) & seen & (land != 80) & (land != 50), least)


class Network:
    """The trained U-Net, run with plain numpy, so the tool needs no deep learning library.

    Each layer is a 3 x 3 convolution. The normalisation used in training is folded into the weights when they are saved.
    """

    def __init__(self, path):
        z = np.load(path)
        self.w = {k: z[k].astype(np.float32) for k in z.files if k[0] in "dul"}
        self.cut = float(z["cut"])
        self.depth = sum(k.startswith("d") and k.endswith("0k") for k in self.w)

    def _conv(self, x, name):
        k, b = self.w[name + "k"], self.w[name + "b"]
        r, (rows, cols) = k.shape[-1] // 2, x.shape[1:]
        p = np.pad(x, ((0, 0), (r, r), (r, r)))
        out = np.repeat(b[:, None], rows * cols, axis=1)
        for i in range(k.shape[2]):
            for j in range(k.shape[3]):
                # numpy before 2.3 takes a very slow path unless the weights lie side by side in memory
                out += np.ascontiguousarray(k[:, :, i, j]) @ p[:, i : i + rows, j : j + cols].reshape(len(x), -1)
        return out.reshape(-1, rows, cols)

    def _block(self, x, name):
        for n in "01":
            x = np.maximum(self._conv(x, name + n), 0)
        return x

    def run(self, x):
        """The chance of water in each cell of six layers whose sides divide by eight."""
        keep = []
        for i in range(self.depth):
            if i:
                n, rows, cols = x.shape
                x = x.reshape(n, rows // 2, 2, cols // 2, 2).max(axis=(2, 4))
            x = self._block(x, f"d{i}")
            keep.append(x)
        for i, k in enumerate(keep[-2::-1]):
            x = self._block(np.concatenate([x.repeat(2, 1).repeat(2, 2), k]), f"u{i}")
        return 1 / (1 + np.exp(-self._conv(x, "l")[0]))

    def chance(self, x):
        return by_tiles(self.run, x)


def by_tiles(run, x, tile=512, edge=48):
    """Work through a large area in overlapping tiles and keep the middle of each."""
    rows, cols = x.shape[1:]
    out, step = np.zeros((rows, cols), np.float32), tile - 2 * edge
    mirror = lambda i, n: np.abs((np.arange(i - edge, i - edge + tile) + n - 1) % (2 * n - 2) - (n - 1))  # noqa: E731
    for r in range(0, rows, step):
        for c in range(0, cols, step):
            v = run(np.asarray(x[:, mirror(r, rows)][:, :, mirror(c, cols)], np.float32))
            out[r : r + step, c : c + step] = v[edge : edge + step, edge : edge + step][: rows - r, : cols - c]
    return out


def flood(chance, cut, land, seen, least=0):
    """Flood water: likely water that is not a river or lake in ordinary times. Built-up land is left out: radar cannot see water between buildings."""
    m = (chance > cut) & seen & (land != 80) & (land != 50)
    return tidy(m, least) if least else m
