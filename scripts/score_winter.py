"""Score the published network and its rivals, all unchanged, on the floods of winter 2025/26 that choose_floods.py picked.

    python scripts/score_winter.py --raw <folder>                        every place, then the averages
    python scripts/score_winter.py --raw <folder> --only teme-2026 ...   some places, so that two terminals can share the work
    python scripts/score_winter.py --raw <folder> --collect              the averages, from the places scored so far
    python scripts/score_winter.py --raw <folder> --exam                 the exam again, to check that the rebuilt trees are the published ones

Needs fetch_scenes.py --winter, fetch_gfm.py and train.py (or train.py --trees-only). Writes the "winter" part of results/metrics.json and of
data/tests.json. Nothing is trained or tuned here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from choose_floods import new_ground  # noqa: E402
from evaluate import CELL, by_flood, count, every_map, grade, trees_on_all, truth  # noqa: E402
from fetch_scenes import EXAM, WINTER  # noqa: E402
from flood_radar import tables  # noqa: E402

OURS, LITTLE = "U-Net, as shipped", 1.0  # square km of flood water in the photo, under which an overlap says little


def score(raw, name, places, folder, published, rivals):
    """Hits, false alarms and misses of every method at one place, in cells, on ground the network did not learn from."""
    f, (label, km, seen_day, _, orbit) = raw / "flood", places[name]
    box = tuple(v * 1000 for v in km)
    z, g = np.load(f / f"{folder}/{name}.npz"), np.load(f / f"gfm/{name}.npz")
    t = truth(z)
    t["scored"] = t["scored"] & new_ground(box, 20)
    maps, can, sure = every_map(z, t, km, tables.network(), list(published["settings"].values()), rivals), ~g["cannot_tell"], t["scored"] & ~t["unsure"]
    area = lambda m: round(float(m.sum()) * CELL, 2)  # noqa: E731
    ours = maps[OURS]
    np.savez_compressed(f / f"maps/{name}.npz", ours=ours, water=t["water"], compared=sure)
    when, photo = dt.datetime.fromisoformat(str(z["radar"])), dt.datetime.fromisoformat(f"{seen_day}T11:10+00:00")  # Sentinel-2 crosses England at about ten past eleven
    return dict(
        flood=label, optical=seen_day, radar=str(z["radar"])[:16], orbit=orbit, satellite=str(z["satellite"]), hours_apart=round(abs((photo - when).total_seconds()) / 3600), usual_from=int(z["usual_from"]),
        scored_km2=round(t["scored"].sum() * CELL), compared_km2=round(sure.sum() * CELL), water_in_photo_km2=area(t["water"] & t["scored"]), unsure_km2=area(t["unsure"] & t["scored"]), mapped_where_compared_km2=area(ours & sure), mapped_km2=area(ours),
        counts={k: count(m, t).tolist() for k, m in maps.items()}, strict={k: count(m, t, strict=True).tolist() for k, m in maps.items()},
        copernicus={k: count(g[k], t, can).tolist() for k in ("flood", "water")}, copernicus_strict=count(g["flood"], t, can, strict=True).tolist(), ours_there=count(ours, t, can).tolist(),
        declined=round(float((t["water"] & t["scored"] & ~can).sum() / max((t["water"] & t["scored"]).sum(), 1)), 3),
    )


def by_place(counts):
    g = [grade(c) for c in counts.values()]
    return {k: round(float(np.mean([x[k] for x in g])), 3) for k in ("overlap", "right", "found")} | {"worst": min(x["overlap"] for x in g), "best": max(x["overlap"] for x in g)}


def spread(a, b=None, rounds=10_000):
    """The middle 95% of the average overlap by place, or of its lead over another method, when the places are drawn again at random."""
    v = np.array([grade(a[n])["overlap"] - (grade(b[n])["overlap"] if b else 0) for n in a])
    return [round(float(x), 3) for x in np.percentile(v[np.random.default_rng(0).integers(len(v), size=(rounds, len(v)))].mean(1), [2.5, 97.5])]


def collect(raw):
    out = ROOT / "results/metrics.json"
    m, got = json.loads(out.read_text()), {n: json.loads((raw / f"flood/winter_scores/{n}.json").read_text()) for n in WINTER}
    floods, layer = {n: p["flood"] for n, p in got.items()}, m["copernicus"]["layer"]
    enough = [n for n in got if got[n]["water_in_photo_km2"] >= LITTLE]
    if len(enough) < 3:
        raise SystemExit(f"Only {len(enough)} places have {LITTLE} square km of flood water in the photo: {enough}")
    pick = lambda what, k=None, names=enough: {n: np.array(got[n][what][k] if k else got[n][what], float) for n in names}  # noqa: E731
    methods, other = list(next(iter(got.values()))["counts"]), next(k for k in ("flood", "water") if k != layer)
    ours = pick("counts", OURS)
    w = dict(
        places={n: {k: v for k, v in p.items() if k not in ("counts", "strict", "copernicus", "copernicus_strict", "ours_there")} | dict(
            in_the_score=n in enough, scores={k: grade(c) for k, c in p["counts"].items()}, with_unsure_ground_as_dry=grade(p["strict"][OURS]),
            copernicus=grade(p["copernicus"][layer]) | {"ours_on_the_same_ground": grade(p["ours_there"])},
        ) for n, p in got.items()},
        places_in_the_score=len(enough), floods=len({floods[n] for n in enough}), least_water_km2=LITTLE,
        by_flood={k: by_flood(pick("counts", k), floods) for k in methods},
        by_flood_with_unsure_ground_as_dry={k: by_flood(pick("strict", k), floods) for k in methods},
        by_flood_every_place={k: by_flood(pick("counts", k, list(got)), floods) for k in methods},
        by_place={k: by_place(pick("counts", k)) for k in methods},
        by_place_every_place={k: by_place(pick("counts", k, list(got))) for k in methods},
        copernicus=dict(by_flood=by_flood(pick("copernicus", layer), floods), by_place=by_place(pick("copernicus", layer)), with_unsure_ground_as_dry=by_flood(pick("copernicus_strict"), floods), other_layer=by_flood(pick("copernicus", other), floods)["overlap"], ours_on_the_same_ground=by_flood(pick("ours_there"), floods)),
        range_by_place=spread(ours), lead_over={k: spread(ours, pick("counts", k)) for k in methods if k != OURS},
        first_test_by_place=round(float(np.mean([p["scores"][OURS]["overlap"] for p in m["places"].values()])), 3),
    )
    m["winter"] = w
    out.write_text(json.dumps(m, indent=1) + "\n")
    pc = lambda g: {x: round(100 * g[x]) for x in ("overlap", "right", "found")}  # noqa: E731
    p, tight, brief = pc(w["by_flood"][OURS]), pc(w["by_flood_with_unsure_ground_as_dry"][OURS]), json.loads((ROOT / "data/tests.json").read_text())
    brief["winter_2025_26"] = dict(
        overlap_pct=p["overlap"], right_pct=p["right"], found_pct=p["found"], strict_overlap_pct=tight["overlap"], strict_right_pct=tight["right"],
        floods=w["floods"], places=len(enough), places_mapped=len(got), worst_place_pct=round(100 * w["by_place"][OURS]["worst"]), best_place_pct=round(100 * w["by_place"][OURS]["best"]),
        methods={k: pc(v) for k, v in w["by_flood"].items()} | {"Copernicus service": pc(w["copernicus"]["by_flood"])},
    )
    (ROOT / "data/tests.json").write_text(json.dumps(brief, indent=1) + "\n")
    print(json.dumps({k: v for k, v in w.items() if k != "places"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--exam", action="store_true")
    a = ap.parse_args()
    if not a.collect:
        published, rivals = json.loads((ROOT / "results/metrics.json").read_text()), trees_on_all(a.raw / "flood")
        (a.raw / "flood/winter_scores").mkdir(exist_ok=True), (a.raw / "flood/maps").mkdir(exist_ok=True)
        places, folder = (EXAM, "exam") if a.exam else (WINTER, "winter")
        for name in a.only or places:
            r = score(a.raw, name, places, folder, published, rivals)
            if a.exam:
                print(name, {k: (grade(c)["overlap"], "published", published["exam"][name]["scores"][k]["overlap"]) for k, c in r["counts"].items()}, "Copernicus", grade(r["copernicus"]["flood"])["overlap"], published["exam"][name]["copernicus"]["overlap"], flush=True)
                continue
            (a.raw / f"flood/winter_scores/{name}.json").write_text(json.dumps(r))
            print(name, {k: r[k] for k in ("scored_km2", "water_in_photo_km2", "unsure_km2", "mapped_where_compared_km2", "mapped_km2", "satellite", "hours_apart", "usual_from")}, {k: tuple(grade(c).values()) for k, c in r["counts"].items()}, "Copernicus", grade(r["copernicus"]["flood"]), flush=True)
    if not (a.only or a.exam):
        collect(a.raw)


if __name__ == "__main__":
    main()
