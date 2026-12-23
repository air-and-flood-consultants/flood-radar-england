"""Fetch the radar and optical pictures of nine places in five English floods, on the 20 m National Grid.

    python scripts/fetch_scenes.py --raw <folder>            the nine places the methods are trained and compared on
    python scripts/fetch_scenes.py --raw <folder> --exam     two later floods in new places, opened once, after every choice was made
    python scripts/fetch_scenes.py --raw <folder> --winter   ten places in winter 2025/26, picked by the rule in choose_floods.py
    python scripts/fetch_scenes.py --raw <folder> --dry      the nine places again in February 2023 and in July 2025, which were very dry

Radar is Sentinel-1. The optical pictures are Sentinel-2, from the same day or the day either side, and stand in for the truth. No account is needed.
Reads a few GB over the network and keeps about 800 MB. Allow ten minutes for each place.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flood_radar.radar import _warp, _web, before, ground, land, lonlat, passes, picture, read_key, search  # noqa: E402

SCENES = {  # name: (flood, box in km on the National Grid, optical day, radar day, radar orbit)
    "don-2019": ("November 2019", (440, 390, 490, 430), "2019-11-18", "2019-11-19", 154),
    "aire-2020": ("February 2020", (440, 405, 490, 455), "2020-02-26", "2020-02-27", 132),
    "severn-2020": ("February 2020", (330, 290, 380, 330), "2020-02-29", "2020-02-29", 154),
    "trent-2020": ("February 2020", (450, 335, 500, 385), "2020-03-02", "2020-03-01", 81),
    "ouse-2023": ("November 2023", (460, 210, 510, 260), "2023-11-05", "2023-11-05", 81),
    "trent-2024": ("January 2024", (440, 330, 490, 380), "2024-01-09", "2024-01-09", 154),
    "thames-2024": ("January 2024", (430, 190, 480, 240), "2024-01-09", "2024-01-09", 154),
    "avon-2024": ("January 2024", (375, 215, 425, 265), "2024-01-09", "2024-01-09", 154),
    "nene-2024": ("November 2024", (475, 260, 525, 300), "2024-11-26", "2024-11-26", 132),
}
EXAM = {
    "york-2022": ("February 2022", (440, 455, 490, 495), "2022-02-25", "2022-02-24", 154),
    "somerset-2023": ("January 2023", (325, 120, 355, 150), "2023-01-21", "2023-01-22", 103),
}
WINTER = {  # the ten that scripts/choose_floods.py picked, all after the last flood the network learned from; a test checks them against its list
    "bollin-2025": ("December 2025", (350, 350, 400, 400), "2025-12-19", "2025-12-20", 30),
    "witham-2026": ("March 2026", (500, 350, 550, 400), "2026-03-04", "2026-03-04", 59),
    "chelmer-2026": ("February 2026", (550, 200, 600, 250), "2026-02-16", "2026-02-16", 81),
    "stour-2026": ("February 2026", (350, 100, 400, 150), "2026-02-14", "2026-02-15", 154),
    "arden-2025": ("December 2025", (400, 250, 450, 300), "2025-12-24", "2025-12-24", 81),
    "teme-2026": ("January 2026", (350, 250, 400, 300), "2026-01-28", "2026-01-28", 154),
    "fens-2026": ("February 2026", (500, 250, 550, 300), "2026-02-14", "2026-02-13", 132),
    "windrush-2026": ("February 2026", (400, 200, 450, 250), "2026-02-14", "2026-02-13", 132),
    "tyne-2026": ("March 2026", (350, 550, 400, 600), "2026-03-14", "2026-03-14", 30),
    "devon-2025": ("December 2025", (250, 50, 300, 100), "2025-12-19", "2025-12-19", 103),
}
DRY = ("2023-02-14", "2023-03-07")  # the driest February in England for 30 years
SUMMER = ("2025-07-01", "2025-07-14")  # after the driest spring in England for more than a century


def optical(box, day, web):
    """Green, red, near infrared and shortwave infrared as reflectance, and the picture's own class for each pixel (cloud, shadow and so on)."""
    items = {}
    for f in sorted(search("sentinel-2-l2a", lonlat(box), day, day, web), key=lambda f: f["id"]):
        items[f["properties"]["s2:mgrs_tile"]] = f  # the newest processing of each tile wins
    key, out, kind = read_key("sentinel-2-l2a", web), None, None
    for f in sorted(items.values(), key=lambda f: f["properties"]["eo:cloud_cover"]):
        shift = 1000 if float(f["properties"]["s2:processing_baseline"]) >= 4 else 0
        k = _warp(f"{f['assets']['SCL']['href']}?{key}", box, "nearest")
        b = np.stack([_warp(f"{f['assets'][x]['href']}?{key}", box, "average") for x in ("B03", "B04", "B08", "B11")]).astype(np.float32)
        b = np.where(b > 0, np.maximum(b - shift, 1) / 10_000, np.nan)
        if out is None:
            out, kind = b, k
        else:
            fill = kind == 0
            out, kind = np.where(fill, b, out), np.where(fill, k, kind)
    return out, kind


def pack(v, k):
    return np.where(np.isfinite(v), np.round(v * k), -32768).astype(np.int16)


def dry_days(raw):
    """One radar picture of each of the nine places from the same orbit in a dry winter spell and in a dry summer one, each with what is usual at that time of year."""
    web = _web()
    for folder, days in (("dry", DRY), ("summer", SUMMER)):
        (raw / "flood" / folder).mkdir(parents=True, exist_ok=True)
        for name, (_, km, _, _, orbit) in SCENES.items():
            path, box = raw / f"flood/{folder}/{name}.npz", tuple(v * 1000 for v in km)
            if path.exists() and "usual" in np.load(path):
                continue
            heights = np.load(raw / f"flood/scenes/{name}.npz")["height"].astype(np.float32) / 10
            for when, _, items in passes(box, *days, orbit, web):
                now, _ = picture(items, box, heights, web=web)
                if now is not None and np.isfinite(now[0]).mean() > 0.99:
                    usual, n = before(box, when.date(), orbit, heights, web=web)
                    np.savez_compressed(path, now=pack(now, 100), usual=pack(usual, 100), radar=when.isoformat(), usual_from=n)
                    print(name, when, f"usual from {n} passes", flush=True)
                    break


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--exam", action="store_true")
    ap.add_argument("--winter", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        return dry_days(a.raw)
    places, folder = (WINTER, "winter") if a.winter else (EXAM, "exam") if a.exam else (SCENES, "scenes")
    (a.raw / f"flood/{folder}").mkdir(parents=True, exist_ok=True)
    web = _web()
    for name, (flood, km, seen, day, orbit) in places.items():
        path = a.raw / f"flood/{folder}/{name}.npz"
        if path.exists() or (a.only and name not in a.only):
            continue
        t0, box = time.time(), tuple(v * 1000 for v in km)
        h = ground(box, web)
        key = read_key("sentinel-1-grd", web)
        when, _, items = passes(box, day, day, orbit, web)[0]
        now, angle = picture(items, box, h, key, web)
        usual, n = before(box, dt.date.fromisoformat(day), orbit, h, key, web)
        bands, kind = optical(box, seen, web)
        np.savez_compressed(
            path, now=pack(now, 100), usual=pack(usual, 100), angle=pack(angle, 100), height=pack(h, 10), bands=pack(bands, 10_000), kind=kind.astype(np.uint8),
            land=land(box, web), box=np.array(box), flood=flood, radar=when.isoformat(), optical=seen, orbit=orbit, usual_from=n,
            satellite=items[0]["properties"]["platform"],
        )
        print(name, when, f"usual from {n} passes, clear {np.isin(kind, (4, 5, 6)).mean():.0%}, snow {(kind == 11).mean():.1%}, radar {np.isfinite(now[0]).mean():.0%}, {time.time() - t0:.0f} s, {path.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
