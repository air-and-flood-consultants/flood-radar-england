"""Fetch the open tables that turn a flood map into people and roads.

    python scripts/fetch_places.py --raw <folder>

Postcodes (OS Code-Point Open), residents by postcode (Census 2021), roads (OS Open Roads), and the outline of England (ONS). About 650 MB.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flood_radar.radar import _web  # noqa: E402

OS = "https://api.os.uk/downloads/v1/products"
ONS = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services"
FILES = {
    "os/codepo_gb.zip": f"{OS}/CodePointOpen/downloads?area=GB&format=CSV&redirect",
    "os/oproad_essh_gb.zip": f"{OS}/OpenRoads/downloads?area=GB&format=ESRI%C2%AE+Shapefile&redirect",
    "ons/pcd_p001.csv": "https://www.nomisweb.co.uk/output/census/2021/pcd_p001.csv",
    "ons/countries_2024_bgc.geojson": f"{ONS}/Countries_December_2024_Boundaries_UK_BGC/FeatureServer/0/query?where=1%3D1&outFields=CTRY24CD,CTRY24NM&outSR=27700&f=geojson",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    a = ap.parse_args()
    web = _web()
    for name, url in FILES.items():
        path = a.raw / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with web.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            part = path.with_suffix(".part")
            with open(part, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        part.rename(path)
        print(name, f"{path.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
