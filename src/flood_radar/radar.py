"""Fetch and prepare Sentinel-1 radar pictures: find the pass, calibrate it, and lay it on the National Grid. No account needed."""

from __future__ import annotations

import datetime as dt
import re
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

API = "https://planetarycomputer.microsoft.com/api"
CELL = 20  # metres
FAST = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=6, GDAL_HTTP_RETRY_DELAY=2, GDAL_CACHEMAX=128)


def _web():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(6, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=None), pool_maxsize=8))
    return s


def search(collection, bbox, start, end, web=None):
    """Every picture of a place between two dates (as YYYY-MM-DD)."""
    web, out = web or _web(), []
    body = {"collections": [collection], "bbox": list(bbox), "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 200}
    while body:
        r = web.post(f"{API}/stac/v1/search", json=body, timeout=90)
        r.raise_for_status()
        d = r.json()
        out += d["features"]
        body = next((n["body"] for n in d.get("links", []) if n["rel"] == "next"), None)
    return out


def read_key(collection, web=None):
    """A short-lived anonymous reading key that the archive hands out to anyone."""
    return (web or _web()).get(f"{API}/sas/v1/token/{collection}", timeout=60).json()["token"]


def lonlat(box):
    """A National Grid box (west, south, east, north) as longitudes and latitudes."""
    from pyproj import Transformer

    w, s, e, n = box
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform([w, e, w, e], [s, s, n, n])
    return min(lon), min(lat), max(lon), max(lat)


def passes(box, start, end, orbit=None, web=None):
    """Radar passes over a box: a list of (time, orbit number, pictures), oldest first."""
    found = {}
    for f in search("sentinel-1-grd", lonlat(box), start, end, web):
        p = f["properties"]
        if {"VV", "VH"} <= set(p["sar:polarizations"]) and p["sar:instrument_mode"] == "IW" and orbit in (None, p["sat:relative_orbit"]):
            t = dt.datetime.fromisoformat(p["datetime"].replace("Z", "+00:00"))
            found.setdefault((t.date(), p["sat:relative_orbit"]), []).append((t, f))
    return sorted(((min(t for t, _ in v), k[1], [f for _, f in sorted(v, key=lambda x: x[0])]) for k, v in found.items()), key=lambda x: x[0])


def _warp(url, box, how, nodata=0):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    w, s, e, n = box
    with rasterio.Env(**FAST), rasterio.open(url) as src, WarpedVRT(
        src, crs="EPSG:27700", transform=from_origin(w, n, CELL, CELL), width=(e - w) // CELL, height=(n - s) // CELL, resampling=Resampling[how], src_nodata=nodata, nodata=nodata
    ) as v:
        return v.read(1)


def ground(box, web=None):
    """Ground height above sea level on the 20 m grid, from the Copernicus 30 m height model. Open sea reads as zero."""
    web = web or _web()
    out, key = np.zeros(((box[3] - box[1]) // CELL, (box[2] - box[0]) // CELL), np.float32), read_key("cop-dem-glo-30", web)
    for f in web.post(f"{API}/stac/v1/search", json={"collections": ["cop-dem-glo-30"], "bbox": list(lonlat(box)), "limit": 50}, timeout=90).json()["features"]:
        a = _warp(f"{f['assets']['data']['href']}?{key}", box, "bilinear", nodata=-9999)
        out = np.where(a > -999, a, out)
    return out


def land(box, web=None):
    """What covers each 20 m cell in ordinary times: ESA WorldCover 2021 classes (50 built up, 80 water)."""
    web = web or _web()
    out = np.zeros(((box[3] - box[1]) // CELL, (box[2] - box[0]) // CELL), np.uint8)
    for f in search("esa-worldcover", lonlat(box), "2021-01-01", "2021-12-31", web):
        url = web.get(f"{API}/sas/v1/sign", params={"href": f["assets"]["map"]["href"]}, timeout=60).json()["href"]
        a = _warp(url, box, "mode")
        out = np.where(out == 0, a, out)
    return out


def _numbers(tag, text):
    return [np.array(v.split(), float) for v in re.findall(rf"<{tag}[^>]*>([^<]*)</{tag}>", text)]


class Geometry:
    """Where each place on the ground lies in the radar picture, given how high it is.

    Radar measures distance, so a point ``h`` metres up shows ``h / tan(angle)`` metres nearer to the satellite than it is. The picture comes
    with about 200 tie points, each at its own height. We move them all to height zero, fit a smooth surface through them, and then move each
    place on the ground by its own height before looking it up.
    """

    def __init__(self, ties, calibration):
        from pyproj import Transformer

        line, pixel, lon, lat, height = (np.array([getattr(p, k) for p in ties], float) for k in ("row", "col", "x", "y", "z"))
        e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat)
        first, last = pixel == pixel.min(), pixel == pixel.max()
        away = np.array([(e[last] - e[first]).mean(), (n[last] - n[first]).mean()])
        self.away = away / np.hypot(*away)  # the way the radar looks, over the ground
        # the file scales brightness in two ways, and the ratio between them is the sine of the look angle
        sine = (_numbers("betaNought", calibration)[0] / _numbers("sigmaNought", calibration)[0]) ** 2
        angle = np.interp(pixel, _numbers("pixel", calibration)[0], np.degrees(np.arcsin(np.clip(sine, 0, 1))))
        lean = height / np.tan(np.radians(angle))
        e, n = e - self.away[0] * lean, n - self.away[1] * lean
        self.mid, self.size = (e.mean(), n.mean()), (np.ptp(e) / 2, np.ptp(n) / 2)
        a = self._terms(e, n)
        fit = lambda v: np.linalg.lstsq(a, v, rcond=None)[0]  # noqa: E731
        self.line, self.pixel, self.angle = fit(line), fit(pixel), fit(angle)
        self.error = float(max(np.abs(a @ self.line - line).max(), np.abs(a @ self.pixel - pixel).max())) * 10  # metres

    def _terms(self, e, n):
        x, y = (e - self.mid[0]) / self.size[0], (n - self.mid[1]) / self.size[1]
        return np.stack([x**i * y**j for i in range(6) for j in range(6 - i)], axis=-1)

    def find(self, e, n, height):
        """Line, pixel and look angle of each place. ``height`` is above sea level; the satellite's own surface is about 50 m lower in England."""
        out = np.empty((3, *e.shape), np.float32)
        for i in range(0, len(e), 200):  # strip by strip, because the 21 terms of the surface take a lot of memory
            p = np.s_[i : i + 200]
            angle = self._terms(e[p], n[p]) @ self.angle
            lean = (height[p] + 50) / np.tan(np.radians(angle))
            t = self._terms(e[p] - self.away[0] * lean, n[p] - self.away[1] * lean)
            out[:, p] = t @ self.line, t @ self.pixel, angle
        return out


def _one(feature, box, heights, key, web):
    """One picture on the National Grid: brightness of VV and VH as sigma nought, not yet in decibels, and the look angle."""
    import rasterio
    from rasterio.windows import Window
    from scipy.ndimage import map_coordinates

    a, (w, s, e, n) = feature["assets"], box
    text = lambda k: web.get(f"{a[k]['href']}?{key}", timeout=120).text  # noqa: E731
    with rasterio.Env(**FAST), rasterio.open(f"{a['vv']['href']}?{key}") as src:
        ties = src.gcps[0]
    geo = Geometry(ties, text("schema-calibration-vv"))
    y, x = np.meshgrid(np.arange(n - CELL / 2, s, -CELL), np.arange(w + CELL / 2, e, CELL), indexing="ij")
    line, pixel, angle = geo.find(x, y, heights)
    del x, y
    out = []
    for k in ("vv", "vh"):
        with rasterio.Env(**FAST), rasterio.open(f"{a[k]['href']}?{key}") as src:
            r0, r1 = int(max(line.min() - 8, 0)) // 2 * 2, int(min(line.max() + 8, src.height)) // 2 * 2
            c0, c1 = int(max(pixel.min() - 8, 0)) // 2 * 2, int(min(pixel.max() + 8, src.width)) // 2 * 2
            if r1 - r0 < 16 or c1 - c0 < 16:
                return None
            raw = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
        cal = text(f"schema-calibration-{k}")
        rows = np.concatenate(_numbers("line", cal))
        cols, lut = _numbers("pixel", cal)[0], np.stack(_numbers("sigmaNought", cal))
        near = lut[np.abs(rows - (r0 + r1) / 2).argmin()]
        # average the 10 m pixels two by two: less speckle, and the right size for a 20 m grid
        pool = lambda v: v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2).mean(axis=(1, 3), dtype=np.float32)  # noqa: E731
        seen = pool(raw > 0)
        raw /= np.interp(np.arange(c0, c1), cols, near).astype(np.float32)
        power = pool(np.square(raw, out=raw))
        del raw
        at = [(line - r0 - 0.5) / 2, (pixel - c0 - 0.5) / 2]
        v = map_coordinates(power, at, order=1, cval=0, output=np.float32)
        ok = map_coordinates(seen, at, order=1, cval=0, output=np.float32)
        out.append(np.where(ok > 0.99, v, np.nan))
    return np.stack(out), angle.astype(np.float32)


def picture(features, box, heights, key=None, web=None):
    """One pass on the 20 m National Grid, in decibels: 2 (VV, VH) x rows x columns, and the look angle. Missing ground is not a number."""
    web = web or _web()
    key = key or read_key("sentinel-1-grd", web)
    out, angle = None, None
    for f in features:
        got = _one(f, box, heights, key, web)
        if got is None:
            continue
        out = got[0] if out is None else np.where(np.isfinite(out), out, got[0])
        angle = got[1] if angle is None else angle
    if out is None:
        return None, None
    with np.errstate(all="ignore"):
        return (10 * np.log10(np.maximum(out, 1e-5))).astype(np.float32), angle


def covers(features, box):
    """Whether the pictures of one pass together cover all four corners and the middle of a box."""
    w, s, e, n = lonlat(box)

    def inside(x, y, ring):
        odd = False
        for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                odd = not odd
        return odd

    rings = [r[0] for f in features for r in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"])]
    return all(any(inside(x, y, r) for r in rings) for x, y in ((w, s), (w, n), (e, s), (e, n), ((w + e) / 2, (s + n) / 2)))


def before(box, day, orbit, heights, key=None, web=None, most=6):
    """What the same ground looks like to the same orbit at this time of year: the middle of up to six passes from the two years before.

    The archive starts in October 2014. When there is nothing from the two years before, the two years after are used.
    """
    web = web or _web()
    key = key or read_key("sentinel-1-grd", web)
    found = []
    for years in ((-1, -2), (1, 2)):
        for i in years:
            c = day + dt.timedelta(days=365 * i)
            found += [p for p in passes(box, str(c - dt.timedelta(days=24)), str(c + dt.timedelta(days=24)), orbit, web) if covers(p[2], box)]
        if len(found) >= 3:
            break
    if len(found) > most:
        found = [found[i] for i in np.linspace(0, len(found) - 1, most).round().astype(int)]
    with ThreadPoolExecutor(3) as pool:
        got = [p for p, _ in pool.map(lambda f: picture(f[2], box, heights, key, web), found) if p is not None]
    if len(got) < 3:
        return None, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # ground that no pass covered stays missing
        return np.nanmedian(np.stack(got), axis=0).astype(np.float32), len(got)
