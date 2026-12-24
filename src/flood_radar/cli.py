"""Command line: flood-radar passes | map | tests"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .tool import NotFound, flood_map, how_good, radar_passes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flood-radar", description="Map open flood water anywhere in England from satellite radar, and check it against the official record.")
    ap.add_argument("--version", action="version", version=__version__)
    either = argparse.ArgumentParser(add_help=False)
    either.add_argument("--json", action="store_true", help="print the full answer as JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passes", help="when the radar looked at a place", parents=[either])
    p.add_argument("where", nargs="+", help="a postcode, or latitude and longitude")
    p.add_argument("--from", dest="start", required=True, help="like 2024-01-03")
    p.add_argument("--to", dest="end", required=True, help="like 2024-01-14")
    m = sub.add_parser("map", help="the open flood water around a place on the radar pass closest to a date", parents=[either])
    m.add_argument("where", nargs="+", help="a postcode, or latitude and longitude")
    m.add_argument("--date", required=True, help="like 2024-01-09")
    m.add_argument("--km", type=float, default=10, help="how wide an area, 2 to 30 km; 10 if left out")
    m.add_argument("--orbit", type=int, help="pick one of the passes that the passes command lists")
    m.add_argument("--save", metavar="FOLDER", help="also write the map there, as a web page, GeoJSON and GeoTIFF")
    sub.add_parser("tests", help="how well it did on floods it had not seen", parents=[either])
    # let a latitude and longitude with a minus sign through
    argv = list(sys.argv[1:] if argv is None else argv)
    a, extra = ap.parse_known_args(argv)
    if extra:
        if a.cmd in ("passes", "map") and all(_number(x) for x in extra):
            a.where += extra
        else:
            ap.error("unrecognised: " + " ".join(extra))
    try:
        if a.cmd == "passes":
            r = radar_passes(" ".join(a.where), a.start, a.end)
        elif a.cmd == "map":
            r = flood_map(" ".join(a.where), a.date, a.km, a.orbit, a.save)
        else:
            r = how_good()
    except NotFound as e:
        print(e, file=sys.stderr)
        return 2
    except OSError as e:
        print(f"One of the open data services did not answer ({type(e).__name__}). Try again in a few minutes.", file=sys.stderr)
        return 3
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    elif a.cmd == "passes":
        print(f"Radar passes over {r['place']}, {r['from']} to {r['to']}:")
        for x in r["passes"]:
            print(f"  {x['time']}   orbit {x['orbit']}")
        print(r["note"] if r["passes"] else "None. Try more days.")
    elif a.cmd == "map":
        _say(r, a.orbit)
    else:
        w = r["winter_2025_26"]
        for title, methods in (
            (f"First test, floods of 2019 to 2024. {r['shipped']['places']} places in {r['shipped']['floods']} floods, each mapped by a network that had not seen that flood:", r["methods_on_unseen_floods"]),
            (f"Later test, floods of winter 2025/26, after the network was built. {w['places']} places in {w['floods']} floods, nothing changed:", w["methods"]),
        ):
            print(title)
            print(f"  {'Method':<24}{'Overlap':>8}{'Right':>8}{'Found':>8}")
            for k, v in methods.items():
                print(f"  {k:<24}{v['overlap']:>7}%{v['right']:>7}%{v['found']:>7}%")
        print(f"In the later test the overlap of this map ran from {w['worst_place_pct']}% to {w['best_place_pct']}% at the {w['places']} places scored.")
        few, every = w["little_water"], w["every_place_mapped"]
        print(f"Another {few['places']} places had under 1 square km of water in the photo and are left out above. With them counted too, the overlap is {every['overlap']}%. At those {few['places']}, added together, only {few['right']}% of the water it mapped was water in the photo.")
        print(r["meaning"])
    return 0


def _number(x):
    try:
        float(x)
    except ValueError:
        return False
    return True


def _say(r, orbit=None):
    print(f"{r['place']}, {r['area_km']:g} km across, radar pass {r['radar_pass']['time']}")
    if r["days_from_date_asked"]:
        print(f"That is {r['days_from_date_asked']} day{'s' if r['days_from_date_asked'] > 1 else ''} from the date you asked for." + ("" if orbit else " No closer pass covers the whole area."))
    for k in ("season", "coast", "border"):
        if k in r:
            print(r[k])
    print(f"Open flood water: {r['open_flood_water_km2']} square km. {r['built_up_land_not_mapped_pct']}% of the area is built up and was not mapped.")
    if "often_wet" in r:
        print(r["often_wet"])
    roads = [f"{k} ({v} m)" for k, v in list(r["main_roads_with_water_m"].items())[:8]]
    print("Main roads with water in the same 20 m square: " + (", ".join(roads) or "none") + ".")
    if roads:
        print("  Bridges and banks above the water count too, so check before you say a road was under water.")
    print(f"Postcodes within 100 m of the water: {r['postcodes_within_100_m']}, with {r['residents_of_those_postcodes']:,} residents in 2021. Rural postcodes can be large.")
    o = r["official"]
    if isinstance(o, str):
        print(o)
    elif r["open_flood_water_km2"]:
        n = o["outlines_recorded_for_this_flood"]
        if o["mapped_water_inside_them_pct"] is None:
            print("The mapped water is all outside England, so there is no official record to compare it with.")
        else:
            inside = f" {o['mapped_water_inside_them_pct']}% of the mapped water is inside {'it' if n == 1 else 'them'}." if n else " None of the mapped water is on record in the Environment Agency's open data."
            print(f"Official record: {n or 'no'} outline{'' if n == 1 else 's'} for this flood here.{inside}")
            print(f"{o['mapped_water_outside_flood_zones_2_and_3_pct']}% of the mapped water is outside Flood Zones 2 and 3.")
    print(r["how_good"])
    print(r["note"])
    if r["other_passes"]:
        print("Other passes near that date: " + ", ".join(f"{x['time']} (orbit {x['orbit']})" for x in r["other_passes"]) + ".")
    for f in r.get("files", []):
        print("Saved", f)


if __name__ == "__main__":
    raise SystemExit(main())
