"""Three questions: when did radar look at this place, what was under water that day, and how far can you trust the answer?"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from . import official, tables
from .model import flood, often_wet, stack
from .radar import CELL, _web, before, covers, ground, land, passes, picture, read_key

MARGIN = 1200  # metres read around the area asked for, so its edge is mapped as well as its middle
LEAST = 25  # patches smaller than this many 20 m cells (one hectare) are dropped
FIRST = dt.date(2014, 10, 1)
NOTE = (
    "A first look from satellite radar, not a survey. Radar sees open water. It misses water between buildings, under trees and under tall crops, so an empty map does not mean nobody was "
    "flooded. Very smooth or frozen ground can look like water. It shows the moment the satellite passed, which may be hours or days from the peak."
)
ROADS = "Main roads with mapped water in the same 20 m square. A road on a bridge or bank above the water counts too, so check before you say a road was under water. The two sides of a dual carriageway are counted separately."


class NotFound(ValueError):
    """The place or date is not covered. The message says what to try."""


def _place(where):
    """Easting, northing and a name for a postcode or a latitude and longitude."""
    t = str(where).strip()
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*", t)
    if m:
        from pyproj import Transformer

        lat, lon = map(float, m.groups())
        if not (49 < lat < 61 and -9 < lon < 3):
            raise NotFound("Give latitude first, then longitude, for a place in England. For example: 52.0406 -2.1750")
        e, n = Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat)
        name = f"{lat:.4f}, {lon:.4f}"
        if not tables.in_england(e, n):
            raise NotFound(f"{t} is outside England. The flood records, roads and postcodes here cover England only.")
    else:  # the table holds English postcodes only
        names, es, ns, _ = tables.postcodes()
        pc = re.sub(r"\s+", "", t.upper())
        i = np.searchsorted(names, pc.encode("ascii", "replace")[:8])
        if i >= len(names) or names[i].decode() != pc:
            raise NotFound(f"{t} is not a postcode in England that we know. Give a full postcode such as GL20 5TT, or latitude and longitude.")
        e, n, name = es[i], ns[i], f"{pc[:-3]} {pc[-3:]}"
    return float(e), float(n), name


def _day(text, name="date"):
    try:
        d = text if isinstance(text, dt.date) else dt.date.fromisoformat(str(text).strip())
    except ValueError:
        raise NotFound(f"{text} is not a {name}. Write it like 2024-01-09.") from None
    if d < FIRST:
        raise NotFound(f"The radar archive starts in October 2014, after {d}.")
    if d > dt.date.today():
        raise NotFound(f"{d} is in the future.")
    return d


def _box(e, n, km):
    half = int(round(km * 1000 / 2 / CELL)) * CELL
    e, n = int(e // CELL) * CELL, int(n // CELL) * CELL
    return e - half, n - half, e + half, n + half


SUMMER = "The network learned from floods between November and March. In a dry July, single passes sometimes showed water in fields where there was none, and another pass within four days did not. Map one of the other passes as well before you trust this one."
COAST = "The sea or a tidal estuary is within 3 km of this area. Ground that the usual high tide covers is left out where it is 500 m wide or more, but salt marsh, mud and wet sand can still show as flood water. The map has not been tested on the coast, so check any water near the shore against another source."

SPEAK_UP = 0.5  # square km of often wet ground before the answer warns about it; less is nearly always tarmac or bare ground
OFTEN = "{} square km here is not on the map but looked like open water to the radar in other years too, at this time of year. The map looks for change, so it can miss water on land that floods most winters, as it did on the Ouse Washes in February 2026. It may also be tarmac or smooth bare ground, so check it against another source."


def _pass(when, orbit):
    return {"time": f"{when:%Y-%m-%d %H:%M} UTC", "date": str(when.date()), "orbit": orbit}


def radar_passes(where, start, end, web=None) -> dict:
    """Every time the radar covered a place between two dates."""
    e, n, name = _place(where)
    a, b = _day(start, "start date"), _day(end, "end date")
    if b < a:
        a, b = b, a
    if (b - a).days > 92:
        raise NotFound("Ask for three months or less at a time.")
    box = _box(e, n, 5)
    found = [p for p in passes(box, str(a), str(b), web=web) if covers(p[2], box)]
    return {"place": name, "from": str(a), "to": str(b), "passes": [_pass(t, o) for t, o, _ in found], "note": "Pick the pass closest to the peak of the flood. Between January 2022 and spring 2025 only one satellite was working and gaps of several days are normal."}


def _choose(box, day, orbit, web):
    """The pass closest to a day, within six days either side, and the others on offer."""
    a, b = day - dt.timedelta(days=6), min(day + dt.timedelta(days=6), dt.date.today())
    found = [p for p in passes(box, str(a), str(b), orbit, web) if covers(p[2], box)]
    if not found:
        if orbit is not None:
            raise NotFound(f"Orbit {orbit} did not cover this whole area within six days of {day}. The passes command lists the orbits that covered this place.")
        raise NotFound(f"No radar pass covered this whole area within six days of {day}. Try a smaller area, or another date.")
    noon = dt.datetime.combine(day, dt.time(12), dt.timezone.utc)
    found.sort(key=lambda p: abs(p[0] - noon))
    return found[0], found[1:]


def _how_good(tests):
    """How far to trust a map, in words that go with every answer."""
    t, later = tests["shipped"], tests["winter_2025_26"]
    every, small = later["every_place_mapped"], later["little_water"]
    return (
        f"On floods of winter 2025/26, which came after it was built, the overlap between this map and a satellite photo was {later['overlap_pct']}%. In the first test, on inland winter floods of 2019 to 2024 that it had not seen, it was {t['overlap_pct']}%. "
        f"In the later test {later['right_pct']}% of the water it mapped was water, and it found {later['found_pct']}% of the open water in the photo. In the first test that was {t['right_pct']}% and {t['found_pct']}%. "
        f"The later test is the average of {later['floods']} floods at {later['places']} places, where the overlap ran from {later['worst_place_pct']}% to {later['best_place_pct']}%. With {small['places']} more places of little water counted too, it is {every['overlap']}%. "
        f"Where the flood was small (under 1 square km in a 50 km square), only {small['right']}% of the water it mapped was water in the photo. Some of those photos were taken up to {small['most_hours_apart']} hours from the radar pass, which may explain part of it. "
        f"All of this leaves out ground the photo could not settle, such as wet mud. Counting that as dry, {later['strict_right_pct']}% of the mapped water was water in the later test and {t['strict_right_pct']}% in the first."
    )


def flood_map(where, date,km=10, orbit=None, save=None, web=None) -> dict:
    """Map the open flood water around a place on the radar pass closest to a date, and what it touched."""
    e, n, name = _place(where)
    day = _day(date)
    if not 2 <= km <= 30:
        raise NotFound("The area can be 2 to 30 km across.")
    if save:
        try:
            Path(save).mkdir(parents=True, exist_ok=True)
        except OSError as x:
            raise NotFound(f"The map cannot be saved in {save}: {x.strerror}.") from x
    web, box = web or _web(), _box(e, n, km)
    wide = tuple(v + d for v, d in zip(box, (-MARGIN, -MARGIN, MARGIN, MARGIN)))
    (when, orbit, items), others = _choose(wide, day, orbit, web)
    key, heights = read_key("sentinel-1-grd", web), ground(wide, web)
    now, _ = picture(items, wide, heights, key, web)
    usual, count = before(wide, when.date(), orbit, heights, key, web)
    if usual is None:
        raise NotFound("There are not enough radar pictures from other years to say what this place usually looks like. Try another date.")
    cover = land(wide, web)
    net, k = tables.network(), MARGIN // CELL
    seen = np.isfinite(now[0]) & np.isfinite(usual[0])
    shore = tables.shore_cells(box)
    water = flood(net.chance(stack(now, usual, heights)), net.cut, cover, seen, LEAST)[k:-k, k:-k] & ~shore
    often = often_wet(usual, cover, seen, LEAST)[k:-k, k:-k] & ~shore & ~water
    built = float((cover[k:-k, k:-k] == 50).mean())
    try:
        outlines = official.outlines(box, when.date(), web)
        recorded, zone = official.draw(outlines, box), official.zones(box, web)
    except Exception:  # their service being down should not lose the map
        outlines = recorded = zone = None
    area, share = lambda m: round(float(m.sum()) * CELL**2 / 1e6, 2), lambda m: None if not here.any() else round(100 * float((here & m).sum() / here.sum()))  # noqa: E731
    codes, people = tables.people_near(box, water)
    here = water & tables.england_cells(box)  # England's records say nothing about water over the border
    out = {
        "place": name,
        "area_km": km,
        "radar_pass": _pass(when, orbit),
        "days_from_date_asked": abs((when.date() - day).days),
        "other_passes": [_pass(t_, o) for t_, o, _ in sorted(others)],
        "open_flood_water_km2": area(water),
        "often_wet_and_not_mapped_km2": area(often),
        "main_roads_with_water_m": tables.roads_in(box, water),
        "roads_note": ROADS,
        "postcodes_within_100_m": codes,
        "residents_of_those_postcodes": people,
        "built_up_land_not_mapped_pct": round(100 * built),
        "how_good": _how_good(tables.tests()),
        "compared_with": f"{count} passes of the same orbit at the same time of year",
        "note": NOTE,
    }
    if zone is None:
        out["official"] = "The Environment Agency's map service did not answer, so the map was not compared with it."
    else:
        out["official"] = {
            "outlines_recorded_for_this_flood": len(outlines),
            "mapped_water_inside_them_pct": share(recorded),
            "mapped_water_outside_flood_zones_2_and_3_pct": None if share(zone) is None else 100 - share(zone),
            "meaning": "Outlines in the Environment Agency's open Recorded Flood Outlines for floods that began in the five weeks before the pass or three days after it. The record can take months to be updated, and councils may hold their own.",
        }
    inside = tables.share_in_england(box)
    if inside < 0.98:
        out["border"] = f"About {round(100 * (1 - inside))}% of this area is sea or outside England. Roads and postcodes there are missing, and water there is left out of the comparison with the official record."
    if area(often) >= SPEAK_UP:
        out["often_wet"] = OFTEN.format(area(often))
    if 4 <= when.month <= 10:
        out["season"] = SUMMER
    if tables.shore_cells(tuple(v + d for v, d in zip(box, (-3000, -3000, 3000, 3000)))).any():
        out["coast"] = COAST
    if save:
        try:
            out["files"] = write(Path(save), water, box, out)
        except OSError as x:
            raise NotFound(f"The map cannot be saved in {save}: {x.strerror or x}.") from x
    return out


def shapes(water, box):
    """The water as polygons in longitude and latitude."""
    from pyproj import Transformer
    from rasterio.features import shapes as trace
    from rasterio.transform import from_origin

    to = Transformer.from_crs(27700, 4326, always_xy=True)
    out = []
    for g, _ in trace(water.astype(np.uint8), mask=water, transform=from_origin(box[0], box[3], CELL, CELL)):
        rings = []
        for ring in g["coordinates"]:
            x, y = to.transform(*np.array(ring).T)
            rings.append([[round(a, 5), round(b, 5)] for a, b in zip(x, y)])
        out.append(rings)
    return out


PAGE = """<!doctype html><html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>%s</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>body{margin:0;font:15px/1.45 system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}p{margin:10px 14px;max-width:110ch}#m{flex:1}.leaflet-tile-pane{filter:grayscale(1) opacity(.6)}</style></head>
<body><p><b>%s</b><br>%s</p><div id="m"></div><script>const f=%s,m=L.map('m'),edge=L.polygon(%s,{color:'#3d4650',weight:1.5,dashArray:'5 5',fill:false,interactive:false});m.fitBounds(edge.getBounds());
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:18,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors | Contains modified Copernicus Sentinel data | &copy; ESA WorldCover project 2021 | Copernicus WorldDEM-30 &copy; DLR e.V. and Airbus Defence and Space GmbH'}).addTo(m);
L.geoJSON(f,{style:{color:'#1b64be',weight:1,fillColor:'#257de0',fillOpacity:.6}}).addTo(m);edge.addTo(m)</script></body></html>"""


def write(folder, water, box, about):
    """Save the map as a web page, a GeoJSON file and a GeoTIFF."""
    import rasterio
    from rasterio.transform import from_origin

    from .radar import lonlat

    folder.mkdir(parents=True, exist_ok=True)
    stem = f"flood-{re.sub(r'[^A-Za-z0-9]+', '-', about['place']).strip('-').lower()}-{about['radar_pass']['date']}"
    polygons = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"water": "open flood water", "time": about["radar_pass"]["time"]}, "geometry": {"type": "MultiPolygon", "coordinates": shapes(water, box)}}]}
    (folder / f"{stem}.geojson").write_text(json.dumps(polygons))
    title = f"Open flood water around {about['place']}, {about['radar_pass']['time']}"
    w, s, e, n = box
    edge = [[y, x] for x, y in (lonlat((a, b, a, b))[:2] for a, b in ((w, s), (e, s), (e, n), (w, n)))]
    words = f"{about['open_flood_water_km2']} km² inside the dashed square, the only area mapped. " + " ".join(about[k] for k in ("season", "coast", "often_wet", "how_good", "note") if k in about)
    (folder / f"{stem}.html").write_text(PAGE % (title, title, words, json.dumps(polygons).replace("</", "<\\/"), json.dumps(edge)), encoding="utf-8")
    with rasterio.open(folder / f"{stem}.tif", "w", driver="GTiff", width=water.shape[1], height=water.shape[0], count=1, dtype="uint8", crs="EPSG:27700", transform=from_origin(box[0], box[3], CELL, CELL), compress="deflate") as f:
        f.write(water.astype(np.uint8), 1)
    return [str(folder / f"{stem}{x}") for x in (".html", ".geojson", ".tif")]


def how_good() -> dict:
    """What the tests on unseen floods showed, method by method."""
    return tables.tests()
