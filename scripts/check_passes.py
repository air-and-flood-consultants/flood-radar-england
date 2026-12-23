"""Does a map depend on which satellite pass you pick? Three places, every pass, in a dry winter spell and a dry summer one.

    python scripts/check_passes.py      five minutes; needs the internet, no account

There was no flood in either spell, so any water on these maps is a false alarm, bar the odd real pond. Writes results/passes.json.
"""

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flood_radar import tool  # noqa: E402

PLACES = {"Tewkesbury": "GL20 5TT", "Newark": "53.10 -0.80", "Buckingham": "51.98 -0.95"}
SPELLS = {"winter": ("2023-02-12", "2023-03-04"), "summer": ("2025-07-01", "2025-07-13")}


def main():
    out = {}
    for spell, days in SPELLS.items():
        maps = []
        for name, where in PLACES.items():
            for p in tool.radar_passes(where, *days)["passes"]:
                try:
                    r = tool.flood_map(where, p["date"], orbit=p["orbit"])
                except tool.NotFound:  # the pass covers the middle of the square but not all of it
                    continue
                maps.append({"place": name, "time": p["time"], "orbit": p["orbit"], "km2": r["open_flood_water_km2"]})
                print(spell, maps[-1], flush=True)
        when = lambda m: dt.datetime.strptime(m["time"], "%Y-%m-%d %H:%M UTC")  # noqa: E731
        bad = [m for m in maps if m["km2"] > 0.5]
        for m in bad:  # the least water on any other map of the same place within four days
            m["least_within_4_days"] = min((x["km2"] for x in maps if x is not m and x["place"] == m["place"] and abs(when(x) - when(m)) <= dt.timedelta(days=4)), default=None)
        out[spell] = {"maps": len(maps), "most_km2": max(m["km2"] for m in maps), "over_half_a_km2": bad, "all": maps}
    (ROOT / "results/passes.json").write_text(json.dumps({"square_km_looked_at_each_time": 100, **out}, indent=1) + "\n")
    print({k: (v["maps"], v["most_km2"], len(v["over_half_a_km2"])) for k, v in out.items()})


if __name__ == "__main__":
    main()
