"""Choose the floods of winter 2025/26 for the later test, by a rule that never looks at a map or at what a photo shows on the ground.

    python scripts/choose_floods.py --raw <folder> --gauges   fetch the daily flow of every Environment Agency river gauge since October 2015
    python scripts/choose_floods.py --raw <folder> --old      what the gauges said at the eleven places used before, to set the rule by
    python scripts/choose_floods.py --raw <folder>            apply the rule; writes results/winter_choice.json and docs/WINTER_FLOODS.md
    python scripts/choose_floods.py --raw <folder> --list     only write docs/WINTER_FLOODS.md again, from the saved choice and the gauges

The rule is written out in docs/METHOD.md. It was fixed before any picture of the winter was opened. No account is needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_scenes import EXAM, SCENES  # noqa: E402
from flood_radar import tables  # noqa: E402
from flood_radar.radar import _web, covers, lonlat, passes, read_key, search  # noqa: E402

FLOWS = "https://environment.data.gov.uk/hydrology/id"
YEARS = ("2015-10-01", "2025-09-30")  # what is usual at each gauge: ten years that end before the winter under test


def gauges(raw):
    """Daily mean flow at every gauge, as one table: a row for each day, a column for each gauge."""
    web = _web()
    get = lambda what: web.get(f"{FLOWS}/{what}.json", params={"observedProperty": "waterFlow", "_limit": 5000} | ({"periodName": "daily"} if what == "measures" else {}), timeout=300).json()["items"]  # noqa: E731
    where = {s["@id"]: (s["easting"], s["northing"], s["label"]) for s in get("stations") if "easting" in s}
    ids = {m["station"]["@id"]: m["@id"] for m in get("measures") if m["valueType"] == "mean" and m["station"]["@id"] in where}

    def one(x):
        r = web.get(x[1].replace("http:", "https:") + "/readings.csv", params={"mineq-date": YEARS[0], "maxeq-date": "2026-03-31", "_limit": 100000}, timeout=300)
        r.raise_for_status()
        if not r.text.strip():
            return x[0], None
        d = pd.read_csv(io.StringIO(r.text), usecols=["date", "value"])
        return x[0], d.dropna().drop_duplicates("date").set_index("date").value

    got = {}
    with ThreadPoolExecutor(4) as pool:
        for i, (k, v) in enumerate(pool.map(one, ids.items())):
            if v is not None and len(v):
                got[k] = v
            if i % 100 == 0:
                print(i, "of", len(ids), flush=True)
    flow = pd.DataFrame(got).sort_index()
    flow.index.name = "date"
    (raw / "flood").mkdir(parents=True, exist_ok=True)
    flow.to_parquet(raw / "flood/flow.parquet")
    pd.DataFrame([(k, *where[k]) for k in flow], columns=["id", "e", "n", "name"]).to_csv(raw / "flood/gauges.csv", index=False)
    print(flow.shape, flow.index[0], flow.index[-1])


class Rivers:
    """How many gauges in a box ran high in the week up to a day."""

    def __init__(self, raw, high):
        flow, at = pd.read_parquet(raw / "flood/flow.parquet"), pd.read_csv(raw / "flood/gauges.csv")
        flow.index = pd.to_datetime(flow.index)
        flow = flow.reindex(pd.date_range(flow.index[0], flow.index[-1]))
        usual = flow[YEARS[0] : YEARS[1]]
        keep = (usual.notna().sum() >= 0.8 * len(usual)).to_numpy()
        flow, usual, self.at = flow.loc[:, keep], usual.loc[:, keep], at[keep].reset_index(drop=True)
        level = usual.quantile(1 - high)
        week = flow.rolling(7, min_periods=1).max()  # the seven days that end on the day
        self.high, self.known = week.ge(level, axis=1), week.notna()

    def share(self, box, day):
        """The share of gauges that ran high, and how many there are."""
        a = self.at
        m = ((a.e >= box[0]) & (a.e < box[2]) & (a.n >= box[1]) & (a.n < box[3])).to_numpy()
        n = int(self.known.loc[day].to_numpy()[m].sum())
        return (float(self.high.loc[day].to_numpy()[m].sum() / n) if n else 0.0), n


HIGH, HALF, FEWEST = 0.02, 0.5, 5  # passed on 2% of days; at least half of the gauges; at least five gauges
DAYS = ("2025-11-01", "2026-03-15")
CLEAR_KM2, SNOW, IN_ENGLAND, MOST = 625, 0.01, 0.8, 10
DROPPED = "ten others had a larger share of their gauges high"
STEP = 200  # metres between the points at which the photo's classes are read, enough to add up clear ground


def squares():
    for n in range(0, 700_000, 50_000):
        for e in range(80_000 // 50_000 * 50_000, 700_000, 50_000):
            box = (e, n, e + 50_000, n + 50_000)
            if tables.share_in_england(box) >= IN_ENGLAND:
                yield box


def new_ground(box, step=STEP):
    """Which cells of a box lie outside the nine boxes the network learned from, top row first."""
    e, n = np.arange(box[0] + step / 2, box[2], step), np.arange(box[3] - step / 2, box[1], -step)
    out = np.ones((len(n), len(e)), bool)
    for _, km, *_ in SCENES.values():
        w, s, x, y = (v * 1000 for v in km)
        out &= ~(((n > s) & (n < y))[:, None] & ((e > w) & (e < x))[None])
    return out


def classes(items, box, key):
    """The photo's own class at points 200 m apart. The tiles are laid over each other in the same order as in fetch_scenes.optical."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    from flood_radar.radar import FAST

    tiles = {f["properties"]["s2:mgrs_tile"]: f for f in sorted(items, key=lambda f: f["id"])}
    out, side = np.zeros((50_000 // STEP, 50_000 // STEP), np.uint8), 50_000 // STEP
    for f in sorted(tiles.values(), key=lambda f: f["properties"]["eo:cloud_cover"]):
        with rasterio.Env(**FAST), rasterio.open(f"{f['assets']['SCL']['href']}?{key}") as src, WarpedVRT(src, crs="EPSG:27700", transform=from_origin(box[0], box[3], STEP, STEP), width=side, height=side, src_nodata=0, nodata=0) as v:
            out = np.where(out == 0, v.read(1), out)
    return out


def look(box, rivers, key):
    """Every radar pass over one square in the season, what the gauges said, and how clear each photo within a day was."""
    web, new = _web(), new_ground(box)
    r = dict(square=[v // 1000 for v in box], gauges=rivers.share(box, DAYS[0])[1], new_ground_km2=round(float(new.sum()) * STEP**2 / 1e6))
    found = [(t, o, *rivers.share(box, str(t.date()))) for t, o, items in passes(box, *DAYS, web=web) if covers(items, box)]
    r["passes"], r["most_gauges_high"] = len(found), round(max((s for _, _, s, _ in found), default=0), 3)
    flooded = [x for x in found if x[2] >= HALF and x[3] >= FEWEST]
    r["passes_in_flood"], r["pairs"] = len(flooded), []
    if r["gauges"] < FEWEST:
        return r | {"why": "fewer than five gauges"}
    if not flooded:
        return r | {"why": "never half of its gauges high at a radar pass"}
    photos, one = {}, dt.timedelta(days=1)
    for f in search("sentinel-2-l2a", lonlat(box), str(min(x[0] for x in flooded).date() - one), str(max(x[0] for x in flooded).date() + one), web):
        photos.setdefault(dt.date.fromisoformat(f["properties"]["datetime"][:10]), []).append(f)
    seen = {}
    for t, orbit, share, _ in flooded:
        for day in (t.date() - one, t.date(), t.date() + one):
            if day not in photos:
                continue
            if day not in seen:
                k = classes(photos[day], box, key)
                seen[day] = round(float((np.isin(k, (4, 5, 6)) & new).sum()) * STEP**2 / 1e6), round(float((k == 11).mean()), 4)
            clear, snow = seen[day]
            r["pairs"].append(dict(radar=t.isoformat()[:16], orbit=orbit, photo=str(day), days_apart=abs((day - t.date()).days), gauges_high=round(share, 3), clear_new_ground_km2=clear, snow=snow, fits=bool(clear >= CLEAR_KM2 and snow <= SNOW)))
    fits = sorted((p for p in r["pairs"] if p["fits"]), key=lambda p: (p["days_apart"], -p["gauges_high"], -p["clear_new_ground_km2"]))
    if fits:
        return r | {"best": fits[0]}
    if not r["pairs"]:
        return r | {"why": "no photo within a day of a pass in the flood"}
    if any(p["clear_new_ground_km2"] >= CLEAR_KM2 for p in r["pairs"]):
        return r | {"why": "snow"}
    return r | {"why": "too little new ground" if r["new_ground_km2"] < CLEAR_KM2 else "too much cloud"}


def letters(e, n):
    """The Ordnance Survey's name for a 50 km square whose south west corner is at e, n in km, such as SO SW."""
    x, y = e // 100, n // 100
    first, second = 19 - y - (19 - y) % 5 + (x + 10) // 5, (19 - y) * 5 % 25 + x % 5
    return "".join("ABCDEFGHJKLMNOPQRSTUVWXYZ"[i] for i in (first, second)) + " " + ("N" if n % 100 else "S") + ("E" if e % 100 else "W")


def counted(choice, rivers):
    """Add how many gauges ran high at each square that fitted, and mark the squares that a count would have picked.

    The saved rule says "the most gauges running high". This program ranks by the share of a square's gauges, not by their number.
    """
    fits = [s for s in choice["squares"] if "best" in s]
    for s in fits:
        share, n = rivers.share(tuple(v * 1000 for v in s["square"]), s["best"]["radar"][:10])
        if round(share, 3) != s["best"]["gauges_high"]:
            raise SystemExit(f"The gauges say {share:.3f} at {s['square']}, but the saved choice says {s['best']['gauges_high']}.")
        s["best"] |= dict(gauges_that_ran_high=round(share * n), gauges_known=n)
        s["a_count_would_pick"] = False
        if not s["chosen"]:
            s["why"] = DROPPED
    for s in sorted(fits, key=lambda s: (-s["best"]["gauges_that_ran_high"], -s["best"]["gauges_high"], -s["best"]["clear_new_ground_km2"]))[:MOST]:
        s["a_count_would_pick"] = True
    return choice


def listing(choice):
    """docs/WINTER_FLOODS.md: every square the rule looked at, the day it settled on, and why it was taken or dropped."""
    names, e, n, people = tables.postcodes()
    day = lambda t: f"{int(t[8:10])} {dt.date.fromisoformat(t[:10]):%b %Y}"  # noqa: E731
    rows = []
    for s in choice["squares"]:
        w, b, *_ = s["square"]
        here = (e >= w * 1000) & (e < (w + 50) * 1000) & (n >= b * 1000) & (n < (b + 50) * 1000)
        area = {}
        for name, k in zip(names[here], people[here]):
            a = name.decode()[: 2 if name[1:2].isalpha() else 1]
            area[a] = area.get(a, 0) + int(k)
        p = s.get("best")
        outcome = ("**taken**" if s.get("chosen") else s["why"]) + ("; a count would pick this one" if s.get("a_count_would_pick") and not s["chosen"] else "")
        cells = [letters(w, b), ", ".join(sorted(area, key=lambda a: -area[a])[:3]), str(p["gauges_known"] if p else s["gauges"]), str(p["gauges_that_ran_high"]) if p else "",f"{100 * (p or s)['gauges_high' if p else 'most_gauges_high']:.0f}%", *((day(p["radar"]), day(p["photo"]), f"{p['clear_new_ground_km2']:,}") if p else ("", "", "")), outcome]
        rows.append((not s.get("chosen"), not p, -(p or {"gauges_high": s["most_gauges_high"]})["gauges_high"], -(p["clear_new_ground_km2"] if p else 0), cells))
    text = ["# Every square the rule looked at", "", f"The rule is in [METHOD.md](METHOD.md#a-later-winter). It looked at {len(rows)} squares of 50 km. {sum('best' in s for s in choice['squares'])} fitted, and the {sum(bool(s.get('chosen')) for s in choice['squares'])} with the largest share of their gauges running high were taken.", ""]
    same = sum(bool(s.get("chosen") and s.get("a_count_would_pick")) for s in choice["squares"])
    text += [f"The saved rule said \"the most gauges running high\". The program ranked the squares by share and not by number. By number, {same} of the {MOST} would be the same and {MOST - same} would be other squares. The table marks those.", ""]
    text += ["Postcode areas are the three with the most residents in the square. For a square that fitted, the share of gauges is for the day settled on. For the others it is the highest at any radar pass from 1 November 2025 to 15 March 2026.", "Every pass and photo considered is in [results/winter_choice.json](../results/winter_choice.json).", ""]
    text += ["| Square | Postcode areas | Gauges | Running high | Share | Radar | Photo | Clear new ground, km² | Outcome |", "|---|---|---|---|---|---|---|---|---|"]
    (ROOT / "docs/WINTER_FLOODS.md").write_text("\n".join(text + ["| " + " | ".join(c) + " |" for *_, c in sorted(rows)]) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--gauges", action="store_true")
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        saved = counted(json.loads((ROOT / "results/winter_choice.json").read_text()), Rivers(a.raw, HIGH))
        (ROOT / "results/winter_choice.json").write_text(json.dumps(saved, indent=1) + "\n")
        return listing(saved)
    if a.gauges:
        return gauges(a.raw)
    if a.old:
        for high in (0.05, 0.02, 0.01):
            r = Rivers(a.raw, high)
            print(f"high: passed on {high:.0%} of days. {len(r.at)} gauges")
            for name, (_, km, _, day, _) in (SCENES | EXAM).items():
                print("  ", name, day, "{:.0%} of {}".format(*r.share(tuple(v * 1000 for v in km), day)))
            dry = [r.share(tuple(v * 1000 for v in km), day)[0] for _, km, *_ in SCENES.values() for day in ("2023-02-17", "2025-07-02", "2021-12-15", "2022-12-10")]
            print("   on four days without a flood, the highest share at any place:", f"{max(dry):.0%}", flush=True)
        return None
    rivers, key, out = Rivers(a.raw, HIGH), read_key("sentinel-2-l2a"), []
    with ThreadPoolExecutor(4) as pool:  # nearly all of the time is waiting for the archive
        for r in pool.map(lambda b: look(b, rivers, key), list(squares())):
            out.append(r)
            print(r["square"], r["gauges"], "gauges, most high", r["most_gauges_high"], "|", r.get("why") or r["best"], flush=True)
    ranked = sorted((r for r in out if "best" in r), key=lambda r: (-r["best"]["gauges_high"], -r["best"]["clear_new_ground_km2"]))
    for i, r in enumerate(ranked):
        r["chosen"] = i < MOST
    rule = dict(days=DAYS, gauges_high_at_least=HALF, high_means_passed_on_share_of_days=HIGH, usual=YEARS, fewest_gauges=FEWEST, clear_new_ground_km2=CLEAR_KM2, most_snow=SNOW, in_england=IN_ENGLAND, most_places=MOST)
    (ROOT / "results/winter_choice.json").write_text(json.dumps(counted(dict(rule=rule, squares=out), rivers), indent=1) + "\n")
    listing(json.loads((ROOT / "results/winter_choice.json").read_text()))
    print(len(out), "squares,", len(ranked), "fit,", min(len(ranked), MOST), "chosen")


if __name__ == "__main__":
    main()
