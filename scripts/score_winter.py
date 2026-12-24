"""Score the published network and its rivals, all unchanged, on the floods of winter 2025/26 that choose_floods.py picked.

    python scripts/score_winter.py --raw <folder>                        every place, then the averages
    python scripts/score_winter.py --raw <folder> --only teme-2026 ...   some places, so that two terminals can share the work
    python scripts/score_winter.py --raw <folder> --collect              the averages, from the places scored so far
    python scripts/score_winter.py --raw <folder> --why                  why the Ouse Washes were missed: the same network, with one thing changed at a time
    python scripts/score_winter.py --raw <folder> --exam               the exam again, to check that the rebuilt trees are the published ones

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
from evaluate import CELL, by_flood as average, count, every_map, grade, trees_on_all, truth, unpack  # noqa: E402
from fetch_scenes import EXAM, WINTER  # noqa: E402
from flood_radar import tables  # noqa: E402
from flood_radar.model import OPEN_WATER, flood, often_wet, smooth, stack  # noqa: E402
from flood_radar.tool import LEAST  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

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
    # why it missed or added water: was the ground as dark in other winters, and does the extra water lie beside water in the photo?
    level, before, wet = float(np.median([s["threshold"] for s in published["settings"].values()])), smooth(unpack(z, "usual", 100)[0], 5), t["water"] & sure
    dark = before < level
    missed, extra, near = ~ours & t["water"] & sure, ours & ~t["water"] & sure, distance_transform_edt(~t["water"]) * 20 <= 200
    part = lambda m, of: round(float((m & of).sum() / of.sum()), 3) if of.any() else None  # noqa: E731
    when, photo = dt.datetime.fromisoformat(str(z["radar"])), dt.datetime.fromisoformat(f"{seen_day}T11:10+00:00")  # Sentinel-2 crosses England at about ten past eleven
    return dict(
        flood=label, optical=seen_day, radar=str(z["radar"])[:16], orbit=orbit, satellite=str(z["satellite"]), hours_apart=round(abs((photo - when).total_seconds()) / 3600), usual_from=int(z["usual_from"]),
        scored_km2=round(t["scored"].sum() * CELL), compared_km2=round(sure.sum() * CELL), water_in_photo_km2=area(t["water"] & t["scored"]), unsure_km2=area(t["unsure"] & t["scored"]), mapped_where_compared_km2=area(ours & sure), mapped_km2=area(ours),
        counts={k: count(m, t).tolist() for k, m in maps.items()}, strict={k: count(m, t, strict=True).tolist() for k, m in maps.items()},
        missed_km2=area(missed), missed_that_is_as_dark_in_other_winters=part(dark, missed), water_as_dark_in_other_winters_km2=area(wet & dark), found_there=part(ours, wet & dark), found_elsewhere=part(ours, wet & ~dark),
        missed_decibels_now_and_usual=[round(float(np.median(smooth(unpack(z, k, 100)[0], 5)[missed])), 1) for k in ("now", "usual")] if missed.any() else None, extra_km2=area(extra), extra_within_200_m_of_photo_water=part(near, extra), dry_ground_within_200_m=part(near, sure & ~t["water"]),
        copernicus={k: count(g[k], t, can).tolist() for k in ("flood", "water")}, copernicus_strict={k: count(g[k], t, can, strict=True).tolist() for k in ("flood", "water")}, ours_there=count(ours, t, can).tolist(),
        declined=round(float((t["water"] & t["scored"] & ~can).sum() / max((t["water"] & t["scored"]).sum(), 1)), 3),
    )


def why_fens(raw):
    """What the network would have found on the Ouse Washes with one thing changed at a time. This explains the miss; it is not a score.

    The ground is flood water in the photo that was as dark as open water in other winters too. We paint it, and 60 m around it, as dry land in the
    picture of other winters, or as dark now as it was then.
    """
    from scipy.ndimage import binary_dilation

    z, km, net = np.load(raw / "flood/winter/fens-2026.npz"), (532, 268, 550, 296), tables.network()
    rows, cols = slice((300 - km[3]) * 50, (300 - km[1]) * 50), slice((km[0] - 500) * 50, (km[2] - 500) * 50)
    t = {k: v[rows, cols] for k, v in truth(z).items()}
    now, usual, height, land = unpack(z, "now", 100)[:, rows, cols], unpack(z, "usual", 100)[:, rows, cols], z["height"][rows, cols].astype(np.float32) / 10, z["land"][rows, cols]
    sure = t["scored"] & ~t["unsure"]
    ground = t["water"] & sure & (smooth(usual[0], 5) < OPEN_WATER)
    paint, dry = binary_dilation(ground, iterations=3), np.nanmedian(usual[:, sure & ~t["water"]], 1)
    fresh, calm = usual.copy(), now.copy()
    fresh[:, paint], calm[:, paint] = dry[:, None], usual[:, paint]
    found = lambda a, b: round(float(flood(net.chance(stack(a, b, height)), net.cut, land, t["seen"], LEAST)[ground].mean()), 3)  # noqa: E731
    r = dict(box_km=km, ground_km2=round(float(ground.sum()) * CELL, 2), decibels_now=round(float(np.median(now[0][ground])), 1), decibels_in_other_winters=round(float(np.median(usual[0][ground])), 1), as_it_was=found(now, usual))
    r |= dict(if_dry_in_other_winters=found(now, fresh), if_as_dark_as_in_other_winters=found(calm, usual), if_both=found(calm, fresh))
    out = ROOT / "results/metrics.json"
    out.write_text(json.dumps(json.loads(out.read_text()) | {"fens_what_if": r}, indent=1) + "\n")
    print(json.dumps(r, indent=1))


def by_place(counts):
    g = [grade(c) for c in counts.values()]
    return {k: round(float(np.mean([x[k] for x in g])), 3) for k in ("overlap", "right", "found")} | {"worst": min(x["overlap"] for x in g), "best": max(x["overlap"] for x in g)}


def spread(a, b=None, rounds=10_000):
    """The middle 95% of the average overlap by place, or of its lead over another method, when the places are drawn again at random."""
    v = np.array([grade(a[n])["overlap"] - (grade(b[n])["overlap"] if b else 0) for n in a])
    return [round(float(x), 3) for x in np.percentile(v[np.random.default_rng(0).integers(len(v), size=(rounds, len(v)))].mean(1), [2.5, 97.5])]


def left_out(raw):
    """Ground that looked like open water in other years and is not on our map: how much there is at each place, and how much of it was water in the photo."""
    f, each = raw / "flood", {}
    for name, (_, km, *_) in WINTER.items():
        z, saved = np.load(f / f"winter/{name}.npz"), np.load(f / f"maps/{name}.npz")
        usual = unpack(z, "usual", 100)
        w = often_wet(usual, z["land"], np.isfinite(unpack(z, "now", 100)[0]) & np.isfinite(usual[0])) & ~saved["ours"] & ~tables.shore_cells(tuple(v * 1000 for v in km))
        c = w & saved["compared"]
        each[name] = dict(km2=round(float(w.sum()) * CELL, 2), compared_km2=round(float(c.sum()) * CELL, 2), water_km2=round(float((c & saved["water"]).sum()) * CELL, 2))
        print(name, each[name], flush=True)
    return each


def collect(raw):
    out = ROOT / "results/metrics.json"
    m, got = json.loads(out.read_text()), {n: json.loads((raw / f"flood/winter_scores/{n}.json").read_text()) for n in WINTER}
    floods = {n: p["flood"] for n, p in got.items()}
    enough = [n for n in got if got[n]["water_in_photo_km2"] >= LITTLE]
    if len(enough) < 3:
        raise SystemExit(f"Only {len(enough)} places have {LITTLE} square km of flood water in the photo: {enough}")
    pick = lambda what, k=None, names=enough: {n: np.array(got[n][what][k] if k else got[n][what], float) for n in names}  # noqa: E731
    methods = list(next(iter(got.values()))["counts"])
    total = lambda c: sum(c.values())  # noqa: E731
    few = pick("counts", OURS, [n for n in got if n not in enough])  # the places left out of the main figure, added together
    right, wrong, missed = (round(float(v) * CELL, 2) for v in total(few))
    ours, by_flood = pick("counts", OURS), lambda c, f: average(c, {n: f[n] for n in c})
    w = dict(
        places={n: {k: v for k, v in p.items() if k not in ("counts", "strict", "copernicus", "copernicus_strict", "ours_there")} | dict(
            in_the_score=n in enough, scores={k: grade(c) for k, c in p["counts"].items()}, with_unsure_ground_as_dry=grade(p["strict"][OURS]),
            copernicus={k: grade(c) for k, c in p["copernicus"].items()} | {"ours_on_the_same_ground": grade(p["ours_there"])},
        ) for n, p in got.items()},
        places_in_the_score=len(enough), floods=len({floods[n] for n in enough}), least_water_km2=LITTLE,
        by_flood={k: by_flood(pick("counts", k), floods) for k in methods},
        by_flood_with_unsure_ground_as_dry={k: by_flood(pick("strict", k), floods) for k in methods},
        by_flood_every_place={k: by_flood(pick("counts", k, list(got)), floods) for k in methods},
        little_water_added_together=grade(total(few)) | dict(places=len(few), mapped_and_right_km2=right, mapped_km2=round(right + wrong, 2), in_photo_km2=round(right + missed, 2)),
        overlap_with_another_least_water={str(v): by_flood(pick("counts", OURS, [n for n in got if got[n]["water_in_photo_km2"] >= v]), floods)["overlap"] for v in (0.5, 0.75, 1.0, 1.5, 2.0)},
        every_square_km_once={k: grade(total(pick("counts", k)))["overlap"] for k in methods} | {f"copernicus {k}": grade(total(pick("copernicus", k)))["overlap"] for k in ("flood", "water")},
        by_place={k: by_place(pick("counts", k)) for k in methods},
        by_place_every_place={k: by_place(pick("counts", k, list(got))) for k in methods},
        copernicus={k: dict(by_flood=by_flood(pick("copernicus", k), floods), by_place=by_place(pick("copernicus", k)), with_unsure_ground_as_dry=by_flood(pick("copernicus_strict", k), floods)) for k in ("flood", "water")} | {"ours_on_the_same_ground": by_flood(pick("ours_there"), floods)},
        range_by_place=spread(ours), lead_over={k: spread(ours, pick("counts", k)) for k in methods if k != OURS} | {f"copernicus {k}": spread(pick("ours_there"), pick("copernicus", k)) for k in ("flood", "water")},
        leaving_one_place_out={n: {k: by_flood(pick("counts", k, [x for x in enough if x != n]), floods)["overlap"] for k in methods} for n in enough},
        often_wet_and_not_mapped=left_out(raw),
        first_test_by_place=round(float(np.mean([p["scores"][OURS]["overlap"] for p in m["places"].values()])), 3),
    )
    m["winter"] = w
    out.write_text(json.dumps(m, indent=1) + "\n")
    pc = lambda g: {x: round(100 * g[x]) for x in ("overlap", "right", "found")}  # noqa: E731
    p, tight, brief = pc(w["by_flood"][OURS]), pc(w["by_flood_with_unsure_ground_as_dry"][OURS]), json.loads((ROOT / "data/tests.json").read_text())
    every = w["by_place_every_place"][OURS]
    brief["winter_2025_26"] = dict(
        overlap_pct=p["overlap"], right_pct=p["right"], found_pct=p["found"], strict_overlap_pct=tight["overlap"], strict_right_pct=tight["right"],
        floods=w["floods"], places=len(enough), places_mapped=len(got), worst_place_pct=round(100 * w["by_place"][OURS]["worst"]), best_place_pct=round(100 * w["by_place"][OURS]["best"]),
        every_place_mapped=pc(w["by_flood_every_place"][OURS]) | dict(worst_place=round(100 * every["worst"]), best_place=round(100 * every["best"])),
        little_water=pc(w["little_water_added_together"]) | dict(places=len(few), most_hours_apart=max(got[n]["hours_apart"] for n in few)),
        methods={k: pc(v) for k, v in w["by_flood"].items()} | {"Copernicus, flood layer": pc(w["copernicus"]["flood"]["by_flood"]), "Copernicus, all water": pc(w["copernicus"]["water"]["by_flood"])},
    )
    (ROOT / "data/tests.json").write_text(json.dumps(brief, indent=1) + "\n")
    print(json.dumps({k: v for k, v in w.items() if k != "places"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--exam", action="store_true")
    ap.add_argument("--why", action="store_true")
    a = ap.parse_args()
    if a.why:
        return why_fens(a.raw)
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
