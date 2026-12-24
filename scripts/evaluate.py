"""Work out every number in the README from the saved predictions, and write results/metrics.json and data/tests.json.

    python scripts/evaluate.py --raw <folder>            after train.py
    python scripts/evaluate.py --raw <folder> --exam     also open the two exam floods, with the network and settings that ship

Nothing is trained or tuned here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_scenes import EXAM, SCENES  # noqa: E402
from flood_radar import tables  # noqa: E402
from flood_radar.model import CHANNELS, flood, otsu, smooth, stack  # noqa: E402
from flood_radar.tool import LEAST  # noqa: E402

CELL = 4e-4  # km2
METHODS = ("Otsu split", "threshold", "before and after", "boosted trees", "U-Net")


def unpack(z, k, s):
    return np.where(z[k] == -32768, np.nan, z[k] / s).astype(np.float32)


def truth(z, kinds=(4, 5, 6)):
    """Where the optical picture can be read, where it shows open water, and where it is unsure. The same rules as in train.py."""
    green, red, nir, swir = unpack(z, "bands", 10_000)
    wet = (green - swir) / (green + swir)
    seen = np.isfinite(unpack(z, "now", 100)[0]) & np.isfinite(unpack(z, "usual", 100)[0])
    scored = np.isin(z["kind"], kinds) & seen & np.isfinite(wet) & (z["land"] != 80) & (z["land"] != 50)
    water = (wet > 0.2) & (swir < 0.08) & (nir < 0.2)
    return dict(scored=scored, water=water, unsure=~water & (wet > -0.1), seen=seen)


def count(guess, t, only=None, strict=False):
    """Hits, false alarms and misses in cells. Cells where the picture is unsure count as dry when strict, else are left out."""
    m = t["scored"] & (True if strict else ~t["unsure"]) & (True if only is None else only)
    return np.array([(guess & t["water"] & m).sum(), (guess & ~t["water"] & m).sum(), (~guess & t["water"] & m).sum()], float)


def grade(c):
    h, f, m = map(float, c)
    return dict(overlap=round(h / max(h + f + m, 1), 3), right=round(h / max(h + f, 1), 3), found=round(h / max(h + m, 1), 3))


def by_flood(counts, floods):
    """Average over the floods, each flood counting once, whatever its size."""
    names = sorted(set(floods.values()))
    g = [grade(sum(counts[p] for p in counts if floods[p] == f)) for f in names]
    return {k: round(float(np.mean([x[k] for x in g])), 3) for k in ("overlap", "right", "found")} | {"worst_flood": min(x["overlap"] for x in g), "best_flood": max(x["overlap"] for x in g)}


def touched(name, km, water, official):
    """What the mapped water met, and whether it is on record."""
    box = tuple(v * 1000 for v in km)
    roads, (codes, people) = tables.roads_in(box, water), tables.people_near(box, water)
    here = water & tables.england_cells(box)  # England's records say nothing about water over the border
    n = max(int(here.sum()), 1)
    return dict(
        zones_cover=round(float(official["zone"].mean()), 3),
        flood_water_km2=round(water.sum() * CELL, 1), in_england_km2=round(here.sum() * CELL, 1), outlines=int(official["outlines"]), recorded_km2=round(official["recorded"].sum() * CELL, 1),
        inside_recorded=round(float((here & official["recorded"]).sum() / n), 3), outside_zones=round(float((here & ~official["zone"]).sum() / n), 3),
        main_roads=len(roads), main_roads_m=sum(roads.values()), longest_roads=dict(list(roads.items())[:5]), postcodes=codes, people=people,
        in_england=round(tables.share_in_england(box), 2),
    )


def trees_on_all(f):
    """The boosted trees trained on all five floods, as the network that ships was, and how to lay a new picture out for them."""
    import joblib

    def look(now, usual, height):
        x = stack(now, usual, height)
        return np.concatenate([x, *(np.stack([smooth(x[i], s) for i in range(4)]) for s in (3, 5, 11))]).reshape(18, -1).T.astype(np.float32)

    return joblib.load(f / "trees.joblib") | {"look": look}


def false_alarms(q, usual, z, seen, net, settings, shore):
    """Square km that each method calls flood water, for every 1,000 looked at, in a picture from a dry spell. Any of it is wrong, bar the odd real pond."""
    now = unpack(q, "now", 100)
    look = np.isfinite(now[0]) & seen
    ours = flood(net.chance(stack(now, usual, z["height"].astype(np.float32) / 10)), net.cut, z["land"], look, LEAST)
    b1, (b2, d2) = settings["threshold"], settings["before and after"]
    v, w = smooth(now[0], 5), smooth(usual[0], 5)
    open_land = look & (z["land"] != 80) & (z["land"] != 50)
    maps = {"U-Net, as shipped": ours & ~shore, "threshold": v < b1, "before and after": (v < b2) & (w - v > d2), "Otsu split": v < otsu(v)}
    return {"day": str(q["radar"])[:10]} | {k: round(1000 * float((m & open_land).sum() / open_land.sum()), 2) for k, m in maps.items()}


def every_map(z, t, km, net, settings, rivals):
    """The map of every method for a place that none of them learned from, with the network and the levels that ship."""
    now, usual, height = unpack(z, "now", 100), unpack(z, "usual", 100), z["height"].astype(np.float32) / 10
    ours = flood(net.chance(stack(now, usual, height)), net.cut, z["land"], t["seen"], LEAST) & ~tables.shore_cells(tuple(v * 1000 for v in km))
    b1, b2, d2 = np.median([x["threshold"] for x in settings]), *np.median([x["before and after"] for x in settings], 0)
    v, w = smooth(now[0], 5), smooth(usual[0], 5)
    trees = rivals["trees"].predict_proba(rivals["look"](now, usual, height))[:, 1].reshape(ours.shape) > rivals["cut"]
    return {"Otsu split": v < otsu(v), "threshold": v < b1, "before and after": (v < b2) & (w - v > d2), "boosted trees": trees, "U-Net, as shipped": ours}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--exam", action="store_true")
    a = ap.parse_args()
    f, net = a.raw / "flood", tables.network()
    trained = json.loads((f / "scores.json").read_text())
    floods = {n: v[0] for n, v in SCENES.items()}
    counts, places, dry = {m: {} for m in (*METHODS, "U-Net, as shipped")}, {}, {"dry": {}, "summer": {}}
    gfm, ours_there, declined = {"flood": {}, "water": {}}, {}, {}
    strict, unclassified, gfm_strict = {m: {} for m in counts}, {}, {k: {} for k in gfm}
    (f / "maps").mkdir(exist_ok=True)
    for name, (_, km, seen_day, day, orbit) in SCENES.items():
        z, r = np.load(f / f"scenes/{name}.npz"), trained[name]
        t, u = truth(z), np.load(f / f"unseen/{name}.npy") / 250
        for m in METHODS:
            counts[m][name], strict[m][name] = np.array(r["scores"][m], float), np.array(r["strict"][m], float)
        shore = tables.shore_cells(tuple(v * 1000 for v in km))
        ours = flood(u, r["settings"]["U-Net"], z["land"], t["seen"], LEAST) & ~shore
        strict["U-Net, as shipped"][name], unclassified[name] = count(ours, t, strict=True), count(ours, truth(z, (4, 5, 6, 7)))
        counts["U-Net, as shipped"][name] = count(ours, t)
        g, o = np.load(f / f"gfm/{name}.npz"), np.load(f / f"official/{name}.npz")
        can = ~g["cannot_tell"]  # scored only where the service itself says it can tell, and ours on the same ground
        for k in gfm:
            gfm[k][name], gfm_strict[k][name] = count(g[k], t, can), count(g[k], t, can, strict=True)
        ours_there[name], declined[name] = count(ours, t, can), round(float((t["water"] & t["scored"] & ~can).sum() / (t["water"] & t["scored"]).sum()), 3)
        places[name] = dict(
            flood=SCENES[name][0], optical=seen_day, radar=str(z["radar"])[:16], orbit=orbit, scored_km2=round(t["scored"].sum() * CELL), water_in_photo_km2=round((t["water"] & t["scored"]).sum() * CELL, 1),
            scores={m: grade(c[name]) for m, c in counts.items()}, **touched(name, km, ours, o),
        )
        np.savez_compressed(f / f"maps/{name}.npz", ours=ours, recorded=o["recorded"])
        for season in dry:  # the network that never saw this flood is not kept, so this is the shipped one; there is no water to have learned here
            d = f / f"{season}/{name}.npz"
            if d.exists():
                q = np.load(d)
                dry[season][name] = false_alarms(q, unpack(q, "usual", 100), z, t["seen"], net, r["settings"], shore)
        print(name, places[name]["scores"]["U-Net"], "shipped", places[name]["scores"]["U-Net, as shipped"], "copernicus", grade(gfm["flood"][name]), grade(gfm["water"][name]), *(d.get(name) for d in dry.values()), flush=True)
    both = {k: by_flood(v, floods) for k, v in gfm.items()}
    layer = max(both, key=lambda k: both[k]["overlap"])  # its flood layer and its all-water layer: we count the one that does better
    for n in places:
        places[n]["copernicus"] = grade(gfm[layer][n]) | {"water_it_declined": declined[n]}
    m = dict(
        places=places, floods=len(set(floods.values())), km2=round(sum((k[2] - k[0]) * (k[3] - k[1]) for _, k, *_ in SCENES.values())), layers=list(CHANNELS), cut=net.cut, least_ha=LEAST * CELL * 100,
        unseen={k: by_flood(c, floods) for k, c in counts.items()},
        unseen_with_unsure_ground_as_dry={k: by_flood(c, floods) for k, c in strict.items()},
        shipped_with_unclassified_ground=by_flood(unclassified, floods),
        copernicus=both[layer] | {"layer": layer, "other_layer": min(v["overlap"] for v in both.values()), "ours_on_the_same_ground": by_flood(ours_there, floods), "water_it_declined": round(float(np.mean(list(declined.values()))), 3), "with_unsure_ground_as_dry": by_flood(gfm_strict[layer], floods)},
        settings={n: r["settings"] for n, r in trained.items()},
    )
    for season, d in dry.items():
        if d:
            m[season] = dict(places=d, km2_wrongly_mapped_per_1000={k: round(float(np.mean([x[k] for x in d.values()])), 1) for k in next(iter(d.values())) if k != "day"})
    e, whole = places, sum(p["in_england_km2"] for p in places.values())
    m["records"] = dict(
        places_with_no_outline=[n for n, p in e.items() if not p["outlines"]], water_there_km2=round(sum(p["in_england_km2"] for p in e.values() if not p["outlines"]), 1), water_all_km2=round(whole, 1),
        outside_records=round(sum(p["in_england_km2"] * (1 - p["inside_recorded"]) for p in e.values()) / whole, 3), outside_zones=round(sum(p["in_england_km2"] * p["outside_zones"] for p in e.values()) / whole, 3),
        inside_where_there_are_outlines=round(sum(p["in_england_km2"] * p["inside_recorded"] for p in e.values() if p["outlines"]) / sum(p["in_england_km2"] for p in e.values() if p["outlines"]), 3),
    )
    out = ROOT / "results/metrics.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    m["exam"], m["winter"], m["fens_what_if"] = old.get("exam"), old.get("winter"), old.get("fens_what_if")  # the later winter is scored by score_winter.py
    if a.exam:
        m["exam"], rivals = {}, trees_on_all(f)
        for name, (label, km, seen_day, day, orbit) in EXAM.items():
            z = np.load(f / f"exam/{name}.npz")
            t, o, g = truth(z), np.load(f / f"official/{name}.npz"), np.load(f / f"gfm/{name}.npz")
            maps = every_map(z, t, km, net, [r["settings"] for r in trained.values()], rivals)
            ours = maps["U-Net, as shipped"]
            m["exam"][name] = dict(
                flood=label, optical=seen_day, radar=str(z["radar"])[:16], orbit=orbit, scored_km2=round(t["scored"].sum() * CELL), water_in_photo_km2=round((t["water"] & t["scored"]).sum() * CELL, 1),
                mapped_where_compared_km2=round((ours & t["scored"] & ~t["unsure"]).sum() * CELL, 1), with_unsure_ground_as_dry=grade(count(ours, t, strict=True)),
                scores={k: grade(count(x, t)) for k, x in maps.items()}, copernicus=grade(count(g[layer], t, ~g["cannot_tell"])) | {"ours_on_the_same_ground": grade(count(ours, t, ~g["cannot_tell"]))}, **touched(name, km, ours, o),
            )
            np.savez_compressed(f / f"maps/{name}.npz", ours=ours, recorded=o["recorded"])
            print("EXAM", name, m["exam"][name], flush=True)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(m, indent=1) + "\n")
    ship, tight = m["unseen"]["U-Net, as shipped"], m["unseen_with_unsure_ground_as_dry"]["U-Net, as shipped"]
    brief = dict(
        shipped=dict(overlap_pct=round(100 * ship["overlap"]), right_pct=round(100 * ship["right"]), found_pct=round(100 * ship["found"]), strict_overlap_pct=round(100 * tight["overlap"]), strict_right_pct=round(100 * tight["right"]), floods=m["floods"], places=len(places)),
        methods_on_unseen_floods={k: {x: round(100 * v[x]) for x in ("overlap", "right", "found")} for k, v in m["unseen"].items()},
        meaning="overlap: water both agree on, as a share of water either shows. right: share of mapped water that was water. found: share of open water that was mapped. Percent, averaged over floods, against a satellite photo from the same day or the day either side. Ground the photo could not settle, such as wet mud, is left out.",
        exam={n: {"flood": p["flood"], "overlap": round(100 * p["scores"]["U-Net, as shipped"]["overlap"])} for n, p in (m["exam"] or {}).items()},
        wrongly_mapped_km2_per_1000={f"in a dry {name}": m[k]["km2_wrongly_mapped_per_1000"]["U-Net, as shipped"] for k, name in (("dry", "February"), ("summer", "July")) if k in m},
    )
    (ROOT / "data/tests.json").write_text(json.dumps(brief, indent=1) + "\n")
    print(json.dumps({k: m[k] for k in ("unseen", "copernicus", "records") if k in m}, indent=1), *(m.get(k, {}).get("km2_wrongly_mapped_per_1000") for k in ("dry", "summer")))


if __name__ == "__main__":
    main()
