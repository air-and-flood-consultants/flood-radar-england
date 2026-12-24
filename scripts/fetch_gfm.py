"""Fetch what the Copernicus Global Flood Monitoring service mapped at the same places on the same days, to test against.

    python scripts/fetch_gfm.py --raw <folder>

The service turns every Sentinel-1 picture in the world into a flood map. Its open map service needs no account. We read three layers on our
20 m grid: flooded, all water, and where the service says it cannot tell. Writes <folder>/flood/gfm/<place>.npz.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_scenes import EXAM, SCENES, WINTER  # noqa: E402
from flood_radar.radar import CELL, _web  # noqa: E402

URL = "https://geoserver.gfm.eodc.eu/geoserver/gfm/wms"
LAYERS = {"flood": "observed_flood_extent", "water": "observed_water_extent", "cannot_tell": "exclusion_mask"}


def layer(name, box, day, web):
    """Which 20 m cells a layer paints on a day."""
    from PIL import Image

    w, s, e, n = box
    out = np.zeros(((n - s) // CELL, (e - w) // CELL), bool)
    step = 1000 * CELL
    for y in range(s, n, step):
        for x in range(w, e, step):
            x1, y1 = min(x + step, e), min(y + step, n)
            r = web.get(URL, params=dict(service="WMS", version="1.1.1", request="GetMap", layers=name, styles="", srs="EPSG:27700", bbox=f"{x},{y},{x1},{y1}", width=(x1 - x) // CELL, height=(y1 - y) // CELL, format="image/png", transparent="true", time=f"{day}T00:00:00.000Z"), timeout=180)
            r.raise_for_status()
            if "image" not in r.headers.get("Content-Type", ""):
                raise SystemExit(f"the service answered: {r.text[:300]}")
            a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))[..., 3] > 0
            out[(n - y1) // CELL : (n - y) // CELL, (x - w) // CELL : (x1 - w) // CELL] = a
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    (a.raw / "flood/gfm").mkdir(parents=True, exist_ok=True)
    web = _web()
    for name, (_, km, _, day, _) in (SCENES | EXAM | WINTER).items():
        if a.only and name not in a.only:
            continue
        box = tuple(v * 1000 for v in km)
        got = {k: layer(v, box, day, web) for k, v in LAYERS.items()}
        np.savez_compressed(a.raw / f"flood/gfm/{name}.npz", **got)
        print(name, day, {k: f"{v.sum() * 4e-4:.1f} km2" for k, v in got.items()}, flush=True)


if __name__ == "__main__":
    main()
