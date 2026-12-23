"""Make the small national tables the tool needs: postcodes with their residents, main roads by 20 m cell, and a rough outline of England.

    python scripts/build_data.py --raw <folder>
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL, COLS = 20, 40_000  # the National Grid in 20 m cells, numbered row by row from the south west corner


def countries(raw):
    """England, and all of the UK, down to the usual high tide line."""
    import geopandas as gpd

    g = gpd.read_file(raw / "ons/countries_2024_bgc.geojson").set_crs(27700, allow_override=True)
    return g[g.CTRY24NM == "England"].geometry.union_all(), list(g.geometry)


def postcodes(raw, out):
    head = ["pc", "quality", "e", "n", "country"]
    with zipfile.ZipFile(raw / "os/codepo_gb.zip") as z:
        d = pd.concat(pd.read_csv(io.BytesIO(z.read(f)), header=None, usecols=range(5), names=head) for f in z.namelist() if f.startswith("Data/CSV/") and f.endswith(".csv"))
    d = d[(d.country == "E92000001") & (d.quality < 90) & (d.e > 0)]
    d["pc"] = d.pc.str.replace(" ", "")
    who = pd.read_csv(raw / "ons/pcd_p001.csv")
    who = who.assign(pc=who.Postcode.str.replace(" ", "")).groupby("pc").Count.sum()
    d["people"] = d.pc.map(who).fillna(0).astype(int)
    d = d.sort_values("pc").reset_index(drop=True)
    np.savez_compressed(out / "postcodes.npz", pc=d.pc.to_numpy("S7").view(np.uint8).reshape(-1, 7).T, e=np.diff(d.e, prepend=0).astype(np.int32), n=np.diff(d.n, prepend=0).astype(np.int32), people=d.people.clip(upper=65535).astype(np.uint16))
    print(f"{len(d):,} postcodes, {d.people.sum():,} of {who.sum():,} counted residents placed")


def roads(raw, out, land):
    """Every 20 m cell a motorway, A road or B road runs through, with the road's number."""
    import geopandas as gpd
    import shapely

    shapely.prepare(land)
    zf, got = raw / "os/oproad_essh_gb.zip", []
    with zipfile.ZipFile(zf) as z:
        names = [n for n in z.namelist() if n.endswith("RoadLink.shp")]
    for n in names:
        g = gpd.read_file(f"/vsizip/{zf}/{n}", columns=["class", "roadNumber", "structure"], where="class IN ('Motorway','A Road','B Road')")
        g = g[g.roadNumber.notna() & g.structure.isna()]  # a road in a tunnel does not flood from the river above it
        if not len(g) or not land.intersects(shapely.box(*g.total_bounds)):
            continue
        xy, i = shapely.get_coordinates(shapely.segmentize(shapely.force_2d(g.geometry.values), 10), return_index=True)
        r, c = (xy[:, 1] // CELL).astype(np.int64), (xy[:, 0] // CELL).astype(np.int64)
        got.append(pd.DataFrame({"cell": r * COLS + c, "road": g.roadNumber.to_numpy()[i]}).drop_duplicates())
    d = pd.concat(got).drop_duplicates()
    r, c = np.divmod(d.cell.to_numpy(), COLS)
    d = d[shapely.contains_xy(land, (c + 0.5) * CELL, (r + 0.5) * CELL)].sort_values(["cell", "road"])
    names, which = np.unique(d.road.to_numpy(str), return_inverse=True)
    np.savez_compressed(out / "main_roads.npz", step=np.diff(d.cell, prepend=0).astype(np.uint32), road=which.astype(np.uint16), names=names)
    print(f"{len(d):,} cells of {len(names):,} numbered roads")


def outline(out, england, uk):
    """Which 100 m squares are in England, and which are shore: sea, sand or mud below the usual high tide, at least 500 m across. Top row first."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from scipy.ndimage import binary_dilation, binary_opening

    draw = lambda shapes: rasterize(shapes, (6600, 6600), transform=from_origin(0, 660_000, 100, 100), dtype=np.uint8) > 0  # noqa: E731
    ours, land, five = draw([england]), draw(uk), np.ones((5, 5))
    shore = binary_opening(np.pad(~land, 5, constant_values=True), five)[5:-5, 5:-5]
    channels = ~land & ~shore  # tidal rivers, where a flood is a flood: they belong to the bank beside them
    ours |= channels & binary_dilation(ours, five)
    np.savez_compressed(out / "england.npz", england=np.packbits(ours), shore=np.packbits(shore))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    a = ap.parse_args()
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    land, uk = countries(a.raw)
    postcodes(a.raw, out)
    outline(out, land, uk)
    roads(a.raw, out, land)
    for f in sorted(out.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
