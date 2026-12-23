"""Fetch the Environment Agency's recorded flood outlines and planning flood zones for every place, on the same 20 m grid.

    python scripts/fetch_official.py --raw <folder>

Writes <folder>/flood/official/<place>.npz: `recorded` (inside an outline of a flood that started in the five weeks up to the picture) and `zone`
(inside Flood Zone 2 or 3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_scenes import EXAM, SCENES  # noqa: E402
from flood_radar.official import draw, outlines, zones  # noqa: E402
from flood_radar.radar import _web  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    a = ap.parse_args()
    out, web = a.raw / "flood/official", _web()
    out.mkdir(parents=True, exist_ok=True)
    for name, (_, km, _, day, _) in (SCENES | EXAM).items():
        box = tuple(v * 1000 for v in km)
        found = outlines(box, day, web)
        rec, zone = draw(found, box), zones(box, web)
        np.savez_compressed(out / f"{name}.npz", recorded=rec, zone=zone, outlines=len(found))
        print(name, len(found), "outlines", f"{rec.sum() * 4e-4:.1f} km2, zone {zone.sum() * 4e-4:.0f} km2", flush=True)


if __name__ == "__main__":
    main()
