"""What the Environment Agency has on record: outlines of past floods, and the flood zones used in planning. Read live, no account needed."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np

from .radar import CELL, _web

DATA = "https://environment.data.gov.uk/spatialdata"
LAYER = "dataset-8c75e700-d465-11e4-8b5b-f0def148f590:Recorded_Flood_Outlines"


def outlines(box, day, web=None, before=35, after=3):
    """Recorded outlines of floods that started in the five weeks up to a day, or within three days after it, in a National Grid box."""
    d = dt.date.fromisoformat(str(day))
    where = f"start_date >= '{d - dt.timedelta(days=before)}' AND start_date <= '{d + dt.timedelta(days=after)}' AND BBOX(shape,{','.join(map(str, box))},'EPSG:27700')"
    q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": LAYER, "outputFormat": "application/json", "srsName": "EPSG:27700", "cql_filter": where, "count": 5000}
    r = (web or _web()).get(f"{DATA}/recorded-flood-outlines/wfs", params=q, timeout=180)
    r.raise_for_status()
    return r.json()["features"]


def draw(features, box):
    """Which 20 m cells lie inside any of the outlines."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    shape = (box[3] - box[1]) // CELL, (box[2] - box[0]) // CELL
    if not features:
        return np.zeros(shape, bool)
    return rasterize([(f["geometry"], 1) for f in features], shape, transform=from_origin(box[0], box[3], CELL, CELL), fill=0, dtype=np.uint8) > 0


def zones(box, web=None):
    """Which 20 m cells lie in Flood Zone 2 or 3, read from the planning map drawn at one pixel a cell."""
    from rasterio.io import MemoryFile

    web, (w, s, e, n) = web or _web(), box
    out = np.zeros(((n - s) // CELL, (e - w) // CELL), bool)
    for x in range(w, e, 25_000):
        for y in range(s, n, 25_000):
            x1, y1 = min(x + 25_000, e), min(y + 25_000, n)
            q = {"service": "WMS", "version": "1.3.0", "request": "GetMap", "layers": "Flood_Zones_2_3_Rivers_and_Sea", "styles": "", "crs": "EPSG:27700", "bbox": f"{x},{y},{x1},{y1}",
                 "width": (x1 - x) // CELL, "height": (y1 - y) // CELL, "format": "image/png", "transparent": "true"}
            r = web.get(f"{DATA}/flood-map-for-planning-flood-zones/wms", params=q, timeout=180)
            r.raise_for_status()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a plain picture carries no map position; we know it already
                with MemoryFile(r.content) as f, f.open() as src:
                    out[(n - y1) // CELL : (n - y) // CELL, (x - w) // CELL : (x1 - w) // CELL] = src.dataset_mask() > 0
    return out
