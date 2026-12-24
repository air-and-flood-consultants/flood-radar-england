import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pytest

from flood_radar import cli, official, radar, tables, tool
from flood_radar.model import by_tiles, flood, otsu, relief, smooth, stack, tidy

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results/metrics.json").read_text())


# the tables


def test_postcodes_are_sorted_and_hold_most_of_the_census():
    names, e, n, people = tables.postcodes()
    assert (np.sort(names) == names).all() and len(names) > 1_400_000
    assert 56_000_000 < people.sum() < 57_000_000
    assert e.min() > 80_000 and e.max() < 660_000 and n.min() > 5_000 and n.max() < 660_000


def test_roads_are_found_where_they_are():
    e, n, _ = tool._place("51.9950 -2.1200")  # the M5 at Ashchurch, east of Tewkesbury
    box = tool._box(e, n, 2)
    found = tables.roads_in(box, np.ones((100, 100), bool))
    assert "M5" in found and 1500 < found["M5"] < 5000
    assert tables.roads_in(box, np.zeros((100, 100), bool)) == {}


def test_people_near_water_grow_with_distance():
    box, m = tool._box(389000, 232000, 4), np.zeros((200, 200), bool)
    m[90:110, 90:110] = True
    near, far = tables.people_near(box, m, 40), tables.people_near(box, m, 400)
    assert 0 <= near[1] <= far[1] and far[0] > near[0]


def test_distance_to_water_is_measured_from_its_edge():
    _, e, n, _ = tables.postcodes()
    box = tool._box(389000, 232000, 4)
    m = np.random.default_rng(1).random((200, 200)) > 0.999
    r, c = np.nonzero(m)
    west, south = box[0] + 20 * c, box[3] - 20 * (r + 1)
    here = (e >= box[0]) & (e < box[2]) & (n >= box[1]) & (n < box[3])
    x, y = e[here][:, None], n[here][:, None]
    away = np.hypot(np.maximum(np.maximum(west - x, x - west - 20), 0), np.maximum(np.maximum(south - y, y - south - 20), 0)).min(1)
    assert tables.people_near(box, m)[0] == (away <= 100).sum() > 0


def test_the_shore_is_left_out_but_tidal_rivers_are_not():
    assert tables.shore_cells((588_000, 344_000, 596_000, 350_000)).mean() > 0.3  # the sands off Wells-next-the-Sea
    assert not tables.shore_cells((478_000, 350_000, 484_000, 362_000)).any()  # the Trent below Newark, where the tide still runs
    assert tables.england_cells((478_000, 350_000, 484_000, 362_000)).all()


# the pieces of the model


def test_tiles_join_up_without_a_seam():
    x = np.random.default_rng(0).normal(size=(2, 700, 530)).astype(np.float32)
    assert np.array_equal(by_tiles(lambda v: v[0], x), x[0])


def test_otsu_splits_two_groups():
    v = np.concatenate([np.random.default_rng(0).normal(-20, 1, 5000), np.random.default_rng(1).normal(-9, 1, 5000)])
    assert -18 < otsu(v) < -11


def test_small_patches_go_and_large_ones_stay():
    m = np.zeros((50, 50), bool)
    m[2:4, 2:4] = m[20:30, 20:30] = True
    out = tidy(m, 25)
    assert out.sum() == 100 and not out[3, 3]


def test_smoothing_ignores_missing_ground():
    v = np.full((9, 9), -10.0, np.float32)
    v[4, 4] = np.nan
    assert np.allclose(smooth(v), -10)


def test_relief_is_low_in_the_valley():
    h = np.abs(np.arange(400) - 200)[None].repeat(200, 0).astype(np.float32)
    above, slope = relief(h)
    assert above[100, 200] < 2 and above[100, 20] > 10 and abs(slope[100, 50] - 1 / 20) < 0.01


def test_rivers_and_towns_are_not_called_flooded():
    chance, land = np.ones((10, 10)), np.full((10, 10), 30)
    land[0], land[1] = 80, 50
    m = flood(chance, 0.5, land, np.ones((10, 10), bool))
    assert not m[:2].any() and m[2:].all()


# the radar geometry


class Tie:
    def __init__(self, row, col, x, y, z):
        self.row, self.col, self.x, self.y, self.z = row, col, x, y, z


def _made_up_pass(heights):
    """Tie points of a made-up picture whose pixels run west to east and are 10 m wide, seen at 35 to 40 degrees."""
    from pyproj import Transformer

    back = Transformer.from_crs(27700, 4326, always_xy=True)
    ties = []
    for i in range(10):
        for j in range(21):
            row, col = i * 1000, j * 1000
            z = heights[(i + j) % len(heights)]
            angle = np.radians(35 + 5 * col / 20000)
            lon, lat = back.transform(400_000 + 10 * col + z / np.tan(angle), 300_000 - 10 * row)
            ties.append(Tie(row, col, lon, lat, z))
    pixels = np.arange(0, 20001, 1000)
    sine = np.sin(np.radians(35 + 5 * pixels / 20000))
    beta, line = np.full(21, 400.0), " ".join
    s = line(f"{v:.9f}" for v in beta / np.sqrt(sine))
    text = f"<pixel count='21'>{line(map(str, pixels))}</pixel><sigmaNought count='21'>{s}</sigmaNought><betaNought count='21'>{line(map(str, beta))}</betaNought>"
    return radar.Geometry(ties, text)


def test_high_ground_is_looked_up_nearer_to_the_satellite():
    g = _made_up_pass([0, 60, 200])
    assert g.error < 5
    e, n = np.array([[500_000.0]]), np.array([[250_000.0]])
    line, pixel, angle = g.find(e, n, np.array([[-50.0]]))
    assert abs(line - 5000).item() < 1 and abs(pixel - 10_000).item() < 1 and abs(angle - 37.5).item() < 0.1
    _, up, _ = g.find(e, n, np.array([[150.0]]))
    assert abs((pixel - up).item() * 10 - 200 / np.tan(np.radians(37.5))) < 10


def test_a_pass_must_cover_every_corner():
    box = (400_000, 300_000, 410_000, 310_000)
    w, s, e, n = radar.lonlat(box)
    square = lambda w, s, e, n: {"geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}}  # noqa: E731
    assert radar.covers([square(w - 1, s - 1, e + 1, n + 1)], box)
    assert not radar.covers([square(w - 1, s - 1, (w + e) / 2, n + 1)], box)
    assert radar.covers([square(w - 1, s - 1, (w + e) / 2 + 0.01, n + 1), square((w + e) / 2, s - 1, e + 1, n + 1)], box)


# the official record


class Web:
    """Stands in for the internet."""

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def get(self, url, params=None, timeout=None):
        self.asked.append(params)
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return self.answer


def test_outlines_are_asked_for_the_right_weeks():
    web = Web({"features": []})
    official.outlines((0, 0, 1, 1), "2024-01-09", web)
    assert "start_date >= '2023-12-05'" in web.asked[0]["cql_filter"] and "start_date <= '2024-01-12'" in web.asked[0]["cql_filter"]


def test_outlines_are_drawn_on_the_grid():
    square = {"geometry": {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [100, 40], [0, 40], [0, 0]]]}}
    m = official.draw([square], (0, 0, 200, 200))
    assert m.shape == (10, 10) and m.sum() == 10 and m[-2:, :5].all()
    assert not official.draw([], (0, 0, 200, 200)).any()


# the whole answer, with made-up radar


@pytest.fixture
def valley(monkeypatch):
    """A flat valley where a lake 4 km by 2 km has appeared since other years."""
    rng = np.random.default_rng(0)

    def one(items, box, *_, **__):
        shape = (2, (box[3] - box[1]) // 20, (box[2] - box[0]) // 20)
        v = rng.normal(0, 0.7, shape).astype(np.float32) + np.array([-10, -17], np.float32)[:, None, None]
        if items == "flood":
            r, c = shape[1] // 2, shape[2] // 2
            v[:, r - 50 : r + 50, c - 100 : c + 100] = rng.normal(0, 0.7, (2, 100, 200)) + np.array([-21, -28])[:, None, None]
        return v, None

    when = dt.datetime(2024, 1, 9, 6, 23, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(tool, "_web", lambda: None)
    monkeypatch.setattr(tool, "read_key", lambda *_: "")
    monkeypatch.setattr(tool, "covers", lambda *_: True)
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [(when - dt.timedelta(days=2), 132, "dry"), (when, 154, "flood"), (when + dt.timedelta(days=3), 30, "dry")])
    monkeypatch.setattr(tool, "ground", lambda box, _: np.full(((box[3] - box[1]) // 20, (box[2] - box[0]) // 20), 12, np.float32))
    monkeypatch.setattr(tool, "land", lambda box, _: np.full(((box[3] - box[1]) // 20, (box[2] - box[0]) // 20), 30, np.uint8))
    monkeypatch.setattr(tool, "picture", one)
    monkeypatch.setattr(tool, "before", lambda box, *_: (one("dry", box)[0], 6))
    monkeypatch.setattr(official, "outlines", lambda *_: [])
    monkeypatch.setattr(official, "zones", lambda box, _: np.ones(((box[3] - box[1]) // 20, (box[2] - box[0]) // 20), bool))


def test_a_new_lake_is_found_and_measured(valley):
    r = tool.flood_map("GL20 5TT", "2024-01-09", km=8)
    assert 7 < r["open_flood_water_km2"] < 9  # the lake is 8 square km
    assert "often_wet" not in r and r["often_wet_and_not_mapped_km2"] < 0.1
    assert r["radar_pass"]["orbit"] == 154 and r["days_from_date_asked"] == 0 and len(r["other_passes"]) == 2
    assert r["official"]["outlines_recorded_for_this_flood"] == 0 and r["official"]["mapped_water_inside_them_pct"] == 0 and r["official"]["mapped_water_outside_flood_zones_2_and_3_pct"] == 0
    assert f"{METRICS['unseen']['U-Net, as shipped']['right'] * 100:.0f}%" in r["how_good"] and "border" not in r


def test_no_water_is_an_answer_too(valley, monkeypatch):
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [(dt.datetime(2024, 1, 7, 17, 50, tzinfo=dt.timezone.utc), 132, "dry")])
    r = tool.flood_map("GL20 5TT", "2024-01-09", km=4)
    assert r["open_flood_water_km2"] == 0 and r["days_from_date_asked"] == 2 and r["main_roads_with_water_m"] == {} and r["postcodes_within_100_m"] == 0
    assert "does not mean nobody was flooded" in r["note"]


def test_a_summer_map_comes_with_a_warning(valley, monkeypatch):
    assert "season" not in tool.flood_map("GL20 5TT", "2024-01-09", km=4)
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [(dt.datetime(2025, 7, 11, 17, 57, tzinfo=dt.timezone.utc), 30, "dry")])
    assert "Map one of the other passes" in tool.flood_map("GL20 5TT", "2025-07-11", km=4)["season"]


def test_land_that_is_wet_most_winters_comes_with_a_warning(valley, monkeypatch):
    monkeypatch.setattr(tool, "before", lambda box, *_: (tool.picture("flood", box)[0], 6))  # the lake is there in other years too
    monkeypatch.setattr(tool, "flood", lambda chance, *_: np.zeros(chance.shape, bool))  # and the network misses it, as it did on the Ouse Washes
    r = tool.flood_map("GL20 5TT", "2024-01-09", km=8)
    assert r["open_flood_water_km2"] == 0 and 7 < r["often_wet_and_not_mapped_km2"] < 9
    assert r["often_wet"].startswith(f"{r['often_wet_and_not_mapped_km2']} square km") and "Ouse Washes" in r["often_wet"]


def test_the_coast_comes_with_a_warning_and_without_the_beach(valley):
    assert "coast" not in tool.flood_map("GL20 5TT", "2024-01-09", km=4)
    r = tool.flood_map("52.9700 0.8500", "2024-01-09", km=8)  # Holkham, where a sixth of the made-up lake lies on the sands
    assert "not been tested on the coast" in r["coast"] and 6 < r["open_flood_water_km2"] < 7


def test_a_wrong_orbit_and_a_bad_folder_are_named(valley, monkeypatch, tmp_path):
    (tmp_path / "afile").write_text("")
    with pytest.raises(tool.NotFound, match="cannot be saved"):
        tool.flood_map("GL20 5TT", "2024-01-09", save=tmp_path / "afile")
    locked = tmp_path / "locked"
    locked.mkdir()

    def full(*_):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as m:
        m.setattr(tool, "write", full)
        with pytest.raises(tool.NotFound, match="cannot be saved in .*locked: Permission denied"):
            tool.flood_map("GL20 5TT", "2024-01-09", km=4, save=locked)
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [])
    with pytest.raises(tool.NotFound, match="Orbit 99 did not cover"):
        tool.flood_map("GL20 5TT", "2024-01-09", orbit=99)


def test_every_postcode_in_the_table_is_taken():
    assert tool._place("E16 2SF")[2] == "E16 2SF"  # Royal Docks, on ground the outline of England calls water


def test_picking_an_orbit_does_not_claim_there_was_no_closer_pass(valley, monkeypatch, capsys):
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [(dt.datetime(2024, 1, 7, 17, 50, tzinfo=dt.timezone.utc), 132, "dry")])
    cli.main(["map", "GL20 5TT", "--date", "2024-01-09", "--orbit", "132"])
    assert "No closer pass" not in capsys.readouterr().out
    cli.main(["map", "GL20 5TT", "--date", "2024-01-09"])
    assert "No closer pass" in capsys.readouterr().out


def test_the_map_survives_the_official_service_being_down(valley, monkeypatch):
    def down(*_):
        raise OSError("no answer")

    monkeypatch.setattr(official, "outlines", down)
    r = tool.flood_map("GL20 5TT", "2024-01-09", km=4)
    assert isinstance(r["official"], str) and r["open_flood_water_km2"] > 5


def test_saved_files_open_and_sit_in_the_right_place(valley, tmp_path):
    import rasterio

    r = tool.flood_map("GL20 5TT", "2024-01-09", km=8, save=tmp_path)
    page, shapes, tif = map(Path, r["files"])
    g = json.loads(shapes.read_text())["features"][0]["geometry"]
    x, y = np.array([p for poly in g["coordinates"] for ring in poly for p in ring]).T
    assert -2.3 < x.min() < x.max() < -2.0 and 51.9 < y.min() < y.max() < 52.1
    with rasterio.open(tif) as f:
        assert f.crs.to_epsg() == 27700 and abs(f.read(1).sum() * 4e-4 - r["open_flood_water_km2"]) < 0.01
    text = page.read_text(encoding="utf-8")
    assert "Open flood water around GL20 5TT" in text and "OpenStreetMap" in text and "Copernicus" in text and "Map one of the other passes" not in text
    square = json.loads(re.search(r"L\.polygon\((\[\[.*?\]\]),", text).group(1))
    assert text.index("fitBounds(") < text.index("addTo(m)")  # Leaflet draws nothing if shapes are added before the map has a view
    assert len(square) == 4 and 51.9 < min(y for y, _ in square) < 51.97 and 52.02 < max(y for y, _ in square) < 52.1


def test_places_on_the_border_are_told_so(valley):
    r = tool.flood_map("53.1900 -2.9000", "2024-01-09", km=20)  # Chester
    assert "outside England" in r["border"]


@pytest.mark.parametrize("where, date, km", [("", "2024-01-09", 10), ("ZZ1 1ZZ", "2024-01-09", 10), ("CF10 1AA", "2024-01-09", 10), ("-2.17 51.99", "2024-01-09", 10), ("51.48 -3.18", "2024-01-09", 10), ("GL20 5TT", "2013-01-09", 10), ("GL20 5TT", "2099-01-09", 10), ("GL20 5TT", "last week", 10), ("GL20 5TT", "2024-01-09", 100), ("GL20 5TT", "2024-01-09", 0)])
def test_what_it_cannot_answer_it_refuses_in_words(valley, where, date, km):
    with pytest.raises(tool.NotFound):
        tool.flood_map(where, date, km)


def test_no_pass_and_too_few_other_years_are_refused(valley, monkeypatch):
    monkeypatch.setattr(tool, "before", lambda *_: (None, 0))
    with pytest.raises(tool.NotFound, match="other years"):
        tool.flood_map("GL20 5TT", "2024-01-09")
    monkeypatch.setattr(tool, "passes", lambda *_, **__: [])
    with pytest.raises(tool.NotFound, match="No radar pass"):
        tool.flood_map("GL20 5TT", "2024-01-09")


def test_other_years_are_the_same_season_and_orbit(monkeypatch):
    asked = []

    def passes(box, a, b, orbit, web):
        asked.append((a, b, orbit))
        return [(dt.datetime.fromisoformat(a), orbit, "x")] * (4 if a > "2016" else 0)

    monkeypatch.setattr(radar, "passes", passes)
    monkeypatch.setattr(radar, "covers", lambda *_: True)
    monkeypatch.setattr(radar, "picture", lambda *_: (np.zeros((2, 5, 5), np.float32), None))
    v, n = radar.before((0, 0, 100, 100), dt.date(2024, 1, 9), 154, None, "key", object())
    assert n == 6 and [a[:4] for a, _, _ in asked] == ["2022", "2021"] and all(o == 154 for *_, o in asked)
    asked.clear()
    _, n = radar.before((0, 0, 100, 100), dt.date(2015, 12, 29), 154, None, "key", object())  # nothing from two years before
    assert n == 6 and [a[:4] for a, _, _ in asked] == ["2014", "2013", "2016", "2017"]


# the command line and the assistant's server


def test_command_line(valley, capsys):
    assert cli.main(["map", "GL20", "5TT", "--date", "2024-01-09", "--km", "8"]) == 0
    out = capsys.readouterr().out
    assert "2024-01-09 06:23 UTC" in out and "Open flood water" in out and "no outlines" in out
    assert cli.main(["map", "51.99", "-2.16", "--date", "2024-01-09", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["place"] == "51.9900, -2.1600"
    assert cli.main(["tests"]) == 0 and "U-Net" in capsys.readouterr().out
    assert cli.main(["map", "nowhere", "--date", "2024-01-09"]) == 2


def test_passes(valley, capsys):
    assert cli.main(["passes", "GL20 5TT", "--from", "2024-01-14", "--to", "2024-01-03"]) == 0
    out = capsys.readouterr().out
    assert "2024-01-03 to 2024-01-14" in out and "orbit 154" in out
    with pytest.raises(tool.NotFound):
        tool.radar_passes("GL20 5TT", "2023-01-01", "2024-01-01")


def test_a_service_that_does_not_answer_is_said_plainly(valley, monkeypatch, capsys):
    def down(*_, **__):
        raise ConnectionError

    monkeypatch.setattr(tool, "passes", down)
    assert cli.main(["map", "GL20 5TT", "--date", "2024-01-09"]) == 3 and "did not answer" in capsys.readouterr().err


def test_the_assistant_server_offers_the_three_questions(valley):
    pytest.importorskip("mcp")
    import asyncio

    from flood_radar.mcp_server import ToolError, flood_map, server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"radar_passes", "flood_map", "how_good_is_it"}
    with pytest.raises(ToolError, match="not a postcode"):
        flood_map("ZZ1 1ZZ", "2024-01-09")


# the words quote the results


def pct(v):
    return f"{100 * v:.0f}%"


def row(text, start):
    """The cells of the first table row that starts like this."""
    line = next(x for x in text.splitlines() if x.replace("*", "").startswith("| " + start))
    return [c.strip().strip("*") for c in line.strip("|").split("|")][1:]


def test_the_readme_quotes_the_results():
    text, u, c = (ROOT / "README.md").read_text(encoding="utf-8"), METRICS["unseen"], METRICS["copernicus"]
    for name, k in (("Split the picture", "Otsu split"), ("Darker than a", "threshold"), ("Darker than usual", "before and after"), ("Boosted trees", "boosted trees"), ("U-Net, a small", "U-Net"), ("U-Net, tidied", "U-Net, as shipped")):
        assert row(text, name) == [pct(u[k][x]) for x in ("overlap", "right", "found")], name
    assert row(text, "Copernicus") == [pct(c[x]) for x in ("overlap", "right", "found")]
    tight = METRICS["unseen_with_unsure_ground_as_dry"]
    assert f"our map scores {pct(tight['U-Net, as shipped']['overlap'])}, {pct(tight['U-Net, as shipped']['right'])} and {pct(tight['U-Net, as shipped']['found'])}." in " ".join(text.split())
    order = lambda d, c: sorted([*d, "Copernicus"], key=lambda k: (d | {"Copernicus": c})[k]["overlap"])  # noqa: E731
    assert order(u, c) == order(tight, c["with_unsure_ground_as_dry"])
    flat, dry, r, x = " ".join(text.split()), METRICS["dry"]["km2_wrongly_mapped_per_1000"], METRICS["records"], METRICS["exam"]
    for words in (
        f"wrongly mapped {dry['U-Net, as shipped']} square km", f"The threshold wrongly mapped {dry['threshold']}.", f"overlap was {pct(x['somerset-2023']['scores']['U-Net, as shipped']['overlap'])}", f"only {pct(x['york-2022']['scores']['U-Net, as shipped']['overlap'])}",
        f"slightly better with {pct(x['york-2022']['copernicus']['overlap'])}", f"{r['water_there_km2']:.0f} of the {r['water_all_km2']:.0f} square km", f"{pct(r['inside_where_there_are_outlines'])} of the water is inside them", f"{pct(1 - r['outside_zones'])} of the mapped water is inside Flood Zones", f"{pct(r['outside_records'])} of what we mapped lies outside every outline",
    ):
        assert words in flat, words
    assert len(r["places_with_no_outline"]) == 5 and len(METRICS["places"]) == 9 and 0.7 < dry["Otsu split"] / 1000 < 0.8


def test_the_method_quotes_the_results():
    text, u = (ROOT / "docs/METHOD.md").read_text(encoding="utf-8"), METRICS["unseen"]
    for name, k in (("Otsu split", "Otsu split"), ("Threshold", "threshold"), ("Before and after", "before and after"), ("Boosted trees", "boosted trees"), ("U-Net |", "U-Net"), ("U-Net as shipped", "U-Net, as shipped")):
        assert row(text, name) == [pct(u[k][x]) for x in ("overlap", "right", "found", "worst_flood")], name
    lines = [[c.strip() for c in x.strip("|").split("|")] for x in text.splitlines() if x.startswith("| R") or x.startswith("| Great") or x.startswith("| Somerset")]
    scores = [x[1:] for x in lines if len(x) == 7]
    assert scores == [[pct(p["scores"][k]["overlap"]) for k in ("threshold", "before and after", "boosted trees", "U-Net", "U-Net, as shipped")] + [pct(p["copernicus"]["overlap"])] for p in METRICS["places"].values()]
    false = [METRICS[k]["km2_wrongly_mapped_per_1000"] for k in ("dry", "summer")]
    for name, k in (("Otsu split | 755", "Otsu split"), ("Before and after | 17", "before and after"), ("Threshold | 9", "threshold"), ("U-Net as shipped | 0.", "U-Net, as shipped")):
        assert [float(v) for v in row(text, name)] == [round(d[k]) if d[k] > 100 else d[k] for d in false], name
    records = [x[2:] for x in lines if len(x) == 6]
    assert records == [[str(p["in_england_km2"]), str(p["outlines"]), pct(p["inside_recorded"]), pct(p["outside_zones"])] for p in (METRICS["places"] | METRICS["exam"]).values()]
    flat, tight, x = " ".join(text.split()), METRICS["unseen_with_unsure_ground_as_dry"], METRICS["exam"]
    assert f"threshold {pct(tight['threshold']['overlap'])}, before and after {pct(tight['before and after']['overlap'])}, boosted trees {pct(tight['boosted trees']['overlap'])}, Copernicus {pct(METRICS['copernicus']['with_unsure_ground_as_dry']['overlap'])}" in flat
    assert f"overlap is {pct(METRICS['shipped_with_unclassified_ground']['overlap'])} and not {pct(u['U-Net, as shipped']['overlap'])}" in flat
    assert f"the map shows {x['york-2022']['mapped_where_compared_km2']} square km of water and the photo {x['york-2022']['water_in_photo_km2']}. (The whole map shows {x['york-2022']['flood_water_km2']}.)" in flat
    assert f"its overlap is {pct(x['somerset-2023']['with_unsure_ground_as_dry']['overlap'])}" in flat and f"{pct(METRICS['records']['outside_records'])} of the mapped water is outside every outline" in flat
    assert f"from {pct(u['U-Net']['worst_flood'])} to {pct(u['U-Net']['best_flood'])} by flood" in flat and f"cover {pct(np.mean([p['zones_cover'] for p in METRICS['places'].values()]))} of the ground" in flat


# the later winter


CHOICE = json.loads((ROOT / "results/winter_choice.json").read_text())
WINTER = METRICS["winter"]


def test_the_later_floods_are_the_ones_the_rule_picks():
    """Work the rule out again from the list of every pass and photo, and compare it with what was fetched and scored."""
    rule, best = CHOICE["rule"], {}
    for s in CHOICE["squares"]:
        for p in s["pairs"]:
            assert p["fits"] == (p["clear_new_ground_km2"] >= rule["clear_new_ground_km2"] and p["snow"] <= rule["most_snow"]) and p["gauges_high"] >= rule["gauges_high_at_least"] and p["days_apart"] <= 1
        fits = sorted((p for p in s["pairs"] if p["fits"]), key=lambda p: (p["days_apart"], -p["gauges_high"], -p["clear_new_ground_km2"]))
        assert bool(fits) == ("best" in s) and ("why" in s) != bool(s.get("chosen"))
        if fits:
            assert s["best"] == fits[0] | {k: s["best"][k] for k in ("gauges_that_ran_high", "gauges_known")}
            best[tuple(s["square"])] = fits[0]
    first = sorted(best, key=lambda k: (-best[k]["gauges_high"], -best[k]["clear_new_ground_km2"]))[: rule["most_places"]]
    assert set(first) == {tuple(s["square"]) for s in CHOICE["squares"] if s.get("chosen")}
    count = lambda s: (-s["best"]["gauges_that_ran_high"], -s["best"]["gauges_high"], -s["best"]["clear_new_ground_km2"])  # noqa: E731
    by_number = {tuple(s["square"]) for s in sorted((s for s in CHOICE["squares"] if "best" in s), key=count)[: rule["most_places"]]}
    assert by_number == {tuple(s["square"]) for s in CHOICE["squares"] if s.get("a_count_would_pick")} and len(by_number & set(first)) == 5
    assert all(round(b["gauges_that_ran_high"] / b["gauges_known"], 3) == b["gauges_high"] for b in (s["best"] for s in CHOICE["squares"] if "best" in s))
    places = _scripts("fetch_scenes").WINTER
    assert {n for n, v in places.items() if WINTER["places"][n]["in_the_score"] and v[1] not in by_number} == {"fens-2026", "teme-2026", "stour-2026"}
    assert {(km, photo, day, orbit) for _, km, photo, day, orbit in places.values()} == {(k, best[k]["photo"], best[k]["radar"][:10], best[k]["orbit"]) for k in first}
    assert set(WINTER["places"]) == set(places) and all(WINTER["places"][n]["radar"] == best[v[1]]["radar"] for n, v in places.items())
    assert min(p["radar"] for p in WINTER["places"].values()) > max(p["radar"] for p in METRICS["places"].values())


def _scripts(name):
    import importlib
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.pop(0)


def test_ground_the_network_learned_from_is_not_scored():
    box = (400_000, 200_000, 450_000, 250_000)  # between the boxes of Oxford and of Tewkesbury
    e, n = np.meshgrid(np.arange(box[0] + 10, box[2], 20), np.arange(box[3] - 10, box[1], -20))
    learned = np.zeros(e.shape, bool)
    for _, km, *_ in _scripts("fetch_scenes").SCENES.values():
        learned |= (e > km[0] * 1000) & (e < km[2] * 1000) & (n > km[1] * 1000) & (n < km[3] * 1000)
    pytest.importorskip("pandas")
    assert np.array_equal(_scripts("choose_floods").new_ground(box, 20), ~learned) and 0.3 < learned.mean() < 0.9


def test_the_averages_of_the_later_winter_add_up():
    counted = {n: p for n, p in WINTER["places"].items() if p["in_the_score"]}
    assert len(counted) == WINTER["places_in_the_score"] and len({p["flood"] for p in counted.values()}) == WINTER["floods"]
    assert all((p["water_in_photo_km2"] >= WINTER["least_water_km2"]) == p["in_the_score"] for p in WINTER["places"].values())
    for k, v in WINTER["by_place"].items():
        each = [p["scores"][k]["overlap"] for p in counted.values()]
        assert abs(np.mean(each) - v["overlap"]) < 0.001 and v["worst"] == min(each) and v["best"] == max(each)


def test_the_places_of_little_water_are_told_beside_the_score(valley, capsys):
    few, ours = WINTER["little_water_added_together"], "U-Net, as shipped"
    left = [p for p in WINTER["places"].values() if not p["in_the_score"]]
    assert few["places"] == len(left) == 5 and abs(few["in_photo_km2"] - sum(p["water_in_photo_km2"] for p in left)) < 0.05 and abs(few["mapped_km2"] - sum(p["mapped_where_compared_km2"] for p in left)) < 0.05
    every, right, hours = pct(WINTER["by_flood_every_place"][ours]["overlap"]), pct(few["right"]), max(p["hours_apart"] for p in left)
    said = tool.flood_map("GL20 5TT", "2024-01-09", km=4)["how_good"]
    for words in (f"satellite photo was {pct(later(ours)['overlap'])}.", f"it was {pct(METRICS['unseen'][ours]['overlap'])}.", f"counted too, it is {every}.", f"only {right} of the water it mapped was water in the photo", f"up to {hours} hours"):
        assert words in said, words
    cli.main(["tests"])
    assert f"counted too, the overlap is {every}." in capsys.readouterr().out
    readme, method = (" ".join((ROOT / f).read_text(encoding="utf-8").split()).replace("*", "") for f in ("README.md", "docs/METHOD.md"))
    top, part = readme.split("## What we found")[0], readme.split("## Does it still work")[1].split(" ## ")[0]
    assert f"counted too, it is {every}." in top and f"only {right} of the water it mapped was water in the photo" in top
    place, scores = WINTER["by_place_every_place"][ours], {n: pct(p["scores"][ours]["overlap"]) for n, p in WINTER["places"].items()}
    once = {k: pct(v) for k, v in WINTER["every_square_km_once"].items()}
    assert scores["rother-2026"] == scores["stour-2026"]
    for words in (
        f"our {pct(later(ours)['overlap'])} is {every}, from {pct(place['worst'])} to {pct(place['best'])} by place", f"({few['mapped_and_right_km2']} of {few['mapped_km2']} square km)", f"up to {hours} hours from the radar", f"our map comes behind: {once[ours]}, against {once['threshold']} for the threshold and {once['copernicus water']} for",
        f"Without them the figure would be {pct(WINTER['leaving_one_place_out']['fens-2026'][ours])}. Kent and Dorset scored {scores['rother-2026']} each. The Teme scored {scores['teme-2026']} and the Witham {scores['witham-2026']}",
    ):
        assert words in part, words
    cut = {k: pct(v) for k, v in WINTER["overlap_with_another_least_water"].items()}
    assert cut["0.5"] == cut["0.75"] and cut["1.5"] == cut["2.0"] and cut["1.0"] == max(cut.values())
    for words in (
        f"the map showed {few['mapped_km2']} square km of water and {few['mapped_and_right_km2']} of that, {right}, was", f"It found {pct(few['found'])} of the {few['in_photo_km2']} square km there. Their overlap is {pct(few['overlap'])}.",
        f"the figure is {cut['0.5']}, at 1.5 or 2 it is {cut['1.5']}.", f"our map has {once[ours]}, the threshold {once['threshold']} and the Copernicus layer of all open water {once['copernicus water']}",
    ):
        assert words in method, words


def test_the_build_step_that_saves_the_gauges_has_what_it_needs():
    assert "pyarrow" in next(x for x in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines() if x.startswith("build ="))


SAID = (("Split the picture", "Otsu split", "Otsu split"), ("Darker than usual", "Before and after", "before and after"), ("Copernicus, flood layer", "Copernicus, flood layer", "flood"), ("Darker than a", "Threshold", "threshold"), ("Boosted trees", "Boosted trees", "boosted trees"), ("Copernicus, all", "Copernicus, all", "water"), ("U-Net, tidied", "U-Net as shipped", "U-Net, as shipped"))


def later(k):
    return WINTER["copernicus"][k]["by_flood"] if k in ("flood", "water") else WINTER["by_flood"][k]


def test_the_words_about_the_later_winter_are_true():
    readme, method = ((ROOT / f).read_text(encoding="utf-8") for f in ("README.md", "docs/METHOD.md"))
    part, whole = readme.split("## Does it still work")[1].split("\n## ")[0], method.split("## A later winter")[1].split("\n## ")[0]
    for simple, plain, k in SAID:
        assert row(part, simple) == [pct(later(k)[x]) for x in ("overlap", "right", "found")], k
        assert row(whole, plain) == [pct(later(k)[x]) for x in ("overlap", "right", "found", "worst_flood")], k
    ours, strict, place = later("U-Net, as shipped"), WINTER["by_flood_with_unsure_ground_as_dry"]["U-Net, as shipped"], WINTER["by_place"]["U-Net, as shipped"]
    top = " ".join(readme.split("## What we found")[0].split())
    assert f"overlapped by {pct(ours['overlap'])}, not {pct(METRICS['unseen']['U-Net, as shipped']['overlap'])}" in top.replace("*", "")
    assert f"from {pct(place['worst'])} to {pct(place['best'])}" in top
    flat, long = " ".join(part.split()), " ".join(whole.split())
    lead, one = [round(100 * v) for v in WINTER["lead_over"]["threshold"]], [p["U-Net, as shipped"] for p in WINTER["leaving_one_place_out"].values()]
    for words in (f"{pct(strict['overlap'])}, {pct(strict['right'])} and {pct(strict['found'])}", f"from {-lead[0]} points behind to {lead[1]} points ahead"):
        assert words in flat and words in long, words
    every = WINTER["by_flood_every_place"]["U-Net, as shipped"]["overlap"], WINTER["by_place_every_place"]["U-Net, as shipped"]["overlap"]
    fens, wet = WINTER["places"]["fens-2026"], WINTER["often_wet_and_not_mapped"]
    for words in (
        f"each place counts once, it is {pct(place['overlap'])}, against {pct(WINTER['first_test_by_place'])} in the first test", f"between {pct(WINTER['range_by_place'][0])} and {pct(WINTER['range_by_place'][1])}", f"{pct(every[0])} by flood and {pct(every[1])} by place",
        f"from {pct(min(one))} to {pct(max(one))}", f"Without the Fens it would be {pct(WINTER['leaving_one_place_out']['fens-2026']['U-Net, as shipped'])}",
        f"{pct(fens['missed_that_is_as_dark_in_other_winters'])} of the water it missed", f"found {pct(fens['found_there'])} of it, and {pct(fens['found_elsewhere'])} of the other water", f"{wet['fens-2026']['km2']:.1f} square km",
        f"{pct(wet['fens-2026']['water_km2'] / wet['fens-2026']['compared_km2'])} of what could be compared was water", f"it was {sum(v['km2'] for n, v in wet.items() if n != 'fens-2026'):.1f} square km, and only {pct(sum(v['water_km2'] for n, v in wet.items() if n != 'fens-2026') / sum(v['compared_km2'] for n, v in wet.items() if n != 'fens-2026'))} was water",
        "from {} points behind to {} points ahead. In the Fens".format(*(round(100 * abs(v)) for v in WINTER["lead_over"]["copernicus water"])), f"our map has {pct(WINTER['copernicus']['ours_on_the_same_ground']['overlap'])}",
    ):
        assert words in long, words
    what = METRICS["fens_what_if"]
    for start, k in (("As they were", "as_it_was"), ("Water now as dark", "if_as_dark_as_in_other_winters"), ("Ground dry", "if_dry_in_other_winters"), ("Both", "if_both")):
        assert row(whole, start) == [pct(what[k])], k
    assert f"we took {what['ground_km2']:.1f} square km" in long and f"rounded from {100 * what['if_both']:.1f}%" in long
    assert f"finds {pct(what['if_dry_in_other_winters'])} of it if we paint that ground dry in the pictures of other winters, and {pct(what['as_it_was'])} as it was" in flat
    names = _scripts("make_map").LATER
    for n, p in WINTER["places"].items():
        s, c = p["scores"], p["copernicus"]
        cells = [f"{p['water_in_photo_km2']:.2f}", f"{p['mapped_where_compared_km2']:.2f}"] + [pct(v["overlap"]) for v in (s["threshold"], s["before and after"], s["boosted trees"], s["U-Net, as shipped"], c["flood"], c["water"])]
        assert row(whole, names[n])[-8:] == cells, n
    brief = tool.how_good()["winter_2025_26"]
    assert {k: v["overlap"] for k, v in brief["methods"].items()} == {n: round(100 * later(k)["overlap"]) for n, k in [*((k, k) for k in WINTER["by_flood"]), ("Copernicus, flood layer", "flood"), ("Copernicus, all water", "water")]}
    assert brief["strict_right_pct"] == round(100 * strict["right"]) and brief["worst_place_pct"] == round(100 * place["worst"])


def test_every_square_the_rule_looked_at_is_listed():
    lines = [x for x in (ROOT / "docs/WINTER_FLOODS.md").read_text(encoding="utf-8").splitlines() if re.match(r"\| [A-Z]{2} [NS][EW] \|", x)]
    assert len(lines) == len(CHOICE["squares"]) and sum("**taken**" in x for x in lines) == CHOICE["rule"]["most_places"]
    for why in {s["why"] for s in CHOICE["squares"] if "why" in s}:
        assert sum(why in x for x in lines) == sum(s.get("why") == why for s in CHOICE["squares"])
    pytest.importorskip("pandas")
    assert _scripts("choose_floods").letters(350, 100) == "ST SE" and _scripts("choose_floods").letters(500, 250) == "TL NW"


def test_the_words_about_summer_are_true():
    p, text = json.loads((ROOT / "results/passes.json").read_text()), " ".join((ROOT / "docs/METHOD.md").read_text(encoding="utf-8").split())
    w, s = p["winter"], p["summer"]
    assert w["most_km2"] < 0.1 and f"none of the {w['maps']} maps showed more than 0.1" in text
    assert f"{len(s['over_half_a_km2'])} of the {s['maps']} maps showed more than half" in text and f"one showed {s['most_km2']:.1f}" in text
    assert all(m["least_within_4_days"] < 0.1 for m in s["over_half_a_km2"])
    places = METRICS["summer"]["places"]
    high = {n: v["U-Net, as shipped"] for n, v in places.items() if v["day"] == "2025-07-03"}
    assert f"Newark had {high['trent-2020']:.1f} and the Great Ouse {high['ouse-2023']:.1f}" in text and max(v["U-Net, as shipped"] for n, v in places.items() if n not in high) < 1.45
    assert f"the same test gave {METRICS['summer']['km2_wrongly_mapped_per_1000']['U-Net, as shipped']}." in " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


def test_the_tool_and_the_page_quote_the_results():
    t = tool.how_good()
    assert t["shipped"]["overlap_pct"] == round(100 * METRICS["unseen"]["U-Net, as shipped"]["overlap"]) and t["shipped"]["floods"] == METRICS["floods"] == 5
    page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert pct(METRICS["unseen"]["U-Net, as shipped"]["overlap"]) in page and f"{METRICS['records']['water_there_km2']:.0f} km²" in page
    assert f"<b>{pct(WINTER['by_flood']['U-Net, as shipped']['overlap'])}</b>" in page and page.count(f"places of little water counted too, it is {pct(WINTER['by_flood_every_place']['U-Net, as shipped']['overlap'])}") == 2
    assert all((ROOT / f"docs/maps/{n}.png").exists() for n in METRICS["places"] | METRICS["exam"] | WINTER["places"])


def test_plain_punctuation():
    for f in [ROOT / "README.md", ROOT / "DATA-LICENCES.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "docs").glob("*.html"), *(ROOT / "src").rglob("*.py")]:
        assert not re.search("[\u2013\u2014]", f.read_text(encoding="utf-8")), f


def test_water_over_the_border_is_not_held_against_the_record():
    box = (330_000, 310_000, 334_000, 318_000)  # Llandrinio in Powys, and Melverley in Shropshire
    m = tables.england_cells(box)
    assert m.shape == (400, 200) and not m[(318_000 - 316_340) // 20, (330_640 - 330_000) // 20] and m[(318_000 - 316_500) // 20, (333_300 - 330_000) // 20]
    for e, n in np.random.default_rng(0).integers((330_000, 310_000), (334_000, 318_000), (200, 2)):
        assert m[(318_000 - 1 - n) // 20, (e - 330_000) // 20] == tables.in_england(e, n) or min(e % 100, n % 100, 100 - e % 100, 100 - n % 100) < 20
