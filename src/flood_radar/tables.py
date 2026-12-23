"""The small national tables that come with the package: postcodes with residents, main roads, a rough outline of England, and the network."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .model import Network

COLS = 40_000  # the National Grid in 20 m cells, numbered row by row from the south west corner


@lru_cache(maxsize=1)
def folder() -> Path:
    here = Path(__file__).resolve()
    for d in (here.parent / "data", here.parents[2] / "data"):
        if (d / "postcodes.npz").exists():
            return d
    raise FileNotFoundError("the data folder is missing; run scripts/build_data.py")


@lru_cache(maxsize=1)
def network() -> Network:
    return Network(folder() / "network.npz")


@lru_cache(maxsize=1)
def tests() -> dict:
    """How well each method did on floods it had not seen."""
    return json.loads((folder() / "tests.json").read_text())


@lru_cache(maxsize=1)
def postcodes():
    """Postcode names, sorted, with eastings, northings and residents."""
    z = np.load(folder() / "postcodes.npz")
    names = np.ascontiguousarray(z["pc"].T).view("S7").ravel()
    return names, np.cumsum(z["e"]), np.cumsum(z["n"]), z["people"].astype(int)


@lru_cache(maxsize=1)
def main_roads():
    """20 m cells with a motorway, A road or B road, sorted, and the number of the road."""
    z = np.load(folder() / "main_roads.npz")
    return np.cumsum(z["step"].astype(np.int64)), z["road"], z["names"]


@lru_cache(maxsize=2)
def _squares(which):
    """The 100 m squares of the National Grid that are "england" or "shore", top row first."""
    return np.unpackbits(np.load(folder() / "england.npz")[which])[: 6600 * 6600].reshape(6600, 6600).astype(bool)


def in_england(e, n):
    """Whether a point is in England, to the nearest 100 m."""
    r, c = int((660_000 - n) // 100), int(e // 100)
    return 0 <= r < 6600 and 0 <= c < 6600 and bool(_squares("england")[r, c])


def _cells(which, box):
    rows, cols = (660_000 - np.arange(box[3] - 10, box[1], -20)) // 100, np.arange(box[0] + 10, box[2], 20) // 100
    out = _squares(which)[np.clip(rows, 0, 6599)][:, np.clip(cols, 0, 6599)]
    return out & ((rows >= 0) & (rows < 6600))[:, None] & ((cols >= 0) & (cols < 6600))[None]


def england_cells(box):
    """Which 20 m cells of a box are in England, top row first, to the nearest 100 m."""
    return _cells("england", box)


def shore_cells(box):
    """Which 20 m cells of a box are sea, or sand and mud that the usual high tide covers, to the nearest 100 m. River channels under 500 m wide are not."""
    return _cells("shore", box)


def share_in_england(box):
    return float(england_cells(box).mean())


def roads_in(box, mask):
    """Metres of each main road that run through the marked 20 m cells of a box, longest first."""
    cell, road, names = main_roads()
    w, s, e, n = (v // 20 for v in box)
    out = {}
    for r in range(s, n):
        a, b = np.searchsorted(cell, (r * COLS + w, r * COLS + e))
        hit = mask[n - 1 - r, cell[a:b] - r * COLS - w]
        for k in road[a:b][hit]:
            out[k] = out.get(k, 0) + 20
    return {str(names[k]): v for k, v in sorted(out.items(), key=lambda x: (-x[1], str(names[x[0]])))}


def people_near(box, mask, metres=100):
    """Postcodes whose middle is within a distance of the edge of the marked cells, and the residents counted there in 2021."""
    from scipy.spatial import cKDTree

    _, e, n, people = postcodes()
    m = (e >= box[0]) & (e < box[2]) & (n >= box[1]) & (n < box[3])
    if not mask.any() or not m.any():
        return 0, 0
    r, c = np.nonzero(mask)
    cells, at = np.column_stack([box[0] + 20 * c + 10, box[3] - 20 * r - 10]), np.column_stack([e[m], n[m]])
    _, i = cKDTree(cells).query(at, k=min(64, len(cells)), distance_upper_bound=metres + 15)  # to the middle of a cell; its corners are 14 m away
    gap = np.abs(np.vstack([cells, [1e9, 1e9]])[i.reshape(len(at), -1)] - at[:, None]) - 10
    hit = np.hypot(*np.maximum(gap, 0).transpose(2, 0, 1)).min(1) <= metres
    return int(hit.sum()), int(people[m][hit].sum())
