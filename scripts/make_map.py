"""Write docs/index.html and the map pictures in docs/maps, from results/metrics.json and the maps evaluate.py saved.

    python scripts/make_map.py --raw <folder>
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
from fetch_scenes import EXAM, SCENES, WINTER  # noqa: E402
from page import bars, legend, render, table  # noqa: E402

NAMES = {
    "don-2019": "River Don, Doncaster and Fishlake", "aire-2020": "River Aire, Leeds to Selby", "severn-2020": "River Severn, Shrewsbury", "trent-2020": "River Trent, Newark",
    "ouse-2023": "Great Ouse, Buckingham to Milton Keynes", "trent-2024": "River Trent, Nottingham and Newark", "thames-2024": "River Thames, Oxford", "avon-2024": "Rivers Severn and Avon, Tewkesbury and Worcester", "nene-2024": "River Nene, Wellingborough to Peterborough",
    "york-2022": "Rivers Ouse and Swale, north of York", "somerset-2023": "Somerset Levels",
}
LATER = {
    "bollin-2025": "Rivers Bollin and Weaver, Cheshire and south Manchester", "witham-2026": "River Witham and the Wolds, Lincolnshire", "chelmer-2026": "Rivers Chelmer, Colne and Stour, Essex", "stour-2026": "Rivers Stour and Yeo, Dorset and Somerset", "arden-2025": "River Avon, Stratford to Coventry",
    "teme-2026": "Rivers Teme and Severn, Ludlow to Worcester", "fens-2026": "Great Ouse and the Fens, St Neots to Chatteris", "windrush-2026": "Rivers Windrush and Evenlode, Cotswolds", "tyne-2026": "River South Tyne, Haltwhistle to Hexham", "rother-2026": "Rivers Rother and Beult, Kent and East Sussex",
}
COLOURS = {"new": "#f47230", "both": "#257de0", "old": "#3d4650", "unknown": "#84b9f3"}
KEY = [(COLOURS["new"], "seen by radar, not in the official record"), (COLOURS["both"], "seen by radar, and in the official record"), (COLOURS["old"], "in the official record, not open water when the radar passed")]
LATER_KEY = [(COLOURS["both"], "on this map and in the photo"), (COLOURS["new"], "on this map only"), (COLOURS["old"], "in the photo only"), (COLOURS["unknown"], "on this map, but not scored: the photo could not tell, or the network learned from this ground")]


def picture(k, box, path):
    """One map as a see-through PNG in the web's own projection, if there is a new one to draw. Returns its corners as latitude and longitude."""
    from PIL import Image
    from rasterio.transform import array_bounds, from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

    here, cols, rows = from_origin(box[0], box[3], 20, 20), (box[2] - box[0]) // 20, (box[3] - box[1]) // 20
    there, w, h = calculate_default_transform("EPSG:27700", "EPSG:3857", cols, rows, *box, resolution=36)
    if k is not None:
        out = np.zeros((h, w), np.uint8)
        reproject(k.astype(np.uint8), out, src_transform=here, src_crs="EPSG:27700", dst_transform=there, dst_crs="EPSG:3857", resampling=Resampling.nearest)
        im = Image.fromarray(out, "P")
        rgb = [0, 0, 0] + [int(COLOURS[c][i : i + 2], 16) for c in ("new", "both", "old", "unknown") for i in (1, 3, 5)]
        im.putpalette(rgb + [0] * (768 - len(rgb)))
        im.save(path, transparency=0, optimize=True)
    elif not path.exists():
        raise SystemExit(f"{path.name} is missing, and so is the map it is drawn from. Run evaluate.py or score_winter.py first.")
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", *array_bounds(h, w, there))
    return [[round(south, 5), round(west, 5)], [round(north, 5), round(east, 5)]]


def against(ours, other):
    """1 on this map only, 2 on both, 3 on the other only."""
    return np.where(ours & other, 2, np.where(ours, 1, np.where(other, 3, 0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, type=Path)
    a = ap.parse_args()
    m = json.loads((ROOT / "results/metrics.json").read_text())
    (ROOT / "docs/maps").mkdir(parents=True, exist_ok=True)
    data, met, scores = [], [], []
    for name, p in (m["places"] | (m["exam"] or {})).items():
        drawn, km = a.raw / f"flood/maps/{name}.npz", (SCENES | EXAM)[name][1]
        z = np.load(drawn) if drawn.exists() else {}
        corners = picture(against(z["ours"], z["recorded"]) if "recorded" in z else None, tuple(v * 1000 for v in km), ROOT / f"docs/maps/{name}.png")  # without a new map, the picture that is there stays
        s = p["scores"]["U-Net, as shipped"]
        data.append(dict(id=name, name=NAMES[name], box=corners, facts={
            "Flood": p["flood"], "Radar passed": p["radar"].replace("T", " ") + " UTC", "Open flood water": f"{p['flood_water_km2']} km²", "On the official record": f"{100 * p['inside_recorded']:.0f}%, in {p['outlines']} outlines" if p["outlines"] else "no outline for this flood",
            "Main roads meeting water": f"{p['main_roads_m'] / 1000:.1f} km", "Residents within 100 m": f"{p['people']:,}", "Overlap with a satellite photo": f"{100 * s['overlap']:.0f}%",
        }))
        where = f"{NAMES[name].removeprefix('Rivers ').removeprefix('River ')}, {p['flood']}"
        met.append([where, p["flood_water_km2"], p["outlines"] or "none", f"{100 * p['inside_recorded']:.0f}%" if p["outlines"] else "", f"{p['main_roads_m'] / 1000:.1f}", f"{p['people']:,}"])
        scores.append([where, *(f"{100 * p['scores'][k]['overlap']:.0f}%" for k in ("threshold", "before and after", "boosted trees", "U-Net, as shipped")), f"{100 * p['copernicus']['overlap']:.0f}%"])
    first, old = next(i for i, d in enumerate(data) if d["id"] == "avon-2024"), len(data)
    w, later = m["winter"], []
    for name, p in w["places"].items():
        drawn = a.raw / f"flood/maps/{name}.npz"
        z = np.load(drawn) if drawn.exists() else {}
        k = np.where(z["compared"], against(z["ours"], z["water"]), np.where(z["ours"], 4, 0)) if "compared" in z else None
        corners, s, both = picture(k, tuple(v * 1000 for v in WINTER[name][1]), ROOT / f"docs/maps/{name}.png"), p["scores"]["U-Net, as shipped"], p["copernicus"]
        score = f"{100 * s['overlap']:.0f}%" if p["in_the_score"] else "not counted, too little water in the photo"
        data.append(dict(id=name, name=LATER[name], box=corners, later=1, facts={
            "Flood": p["flood"], "Radar passed": p["radar"].replace("T", " ") + " UTC", "Photo": f"{p['optical']}, {p['hours_apart']} hours apart", "Water in the photo": f"{p['water_in_photo_km2']:.2f} km²", "On this map, same ground": f"{p['mapped_where_compared_km2']:.2f} km²", "Overlap": score,
        }))
        where = f"{LATER[name].removeprefix('Rivers ').removeprefix('River ')}, {p['flood']}"
        later.append((not p["in_the_score"], -p["water_in_photo_km2"], [where, f"{p['water_in_photo_km2']:.2f}", f"{p['mapped_where_compared_km2']:.2f}", *((f"{100 * v['overlap']:.0f}%" for v in (s, p["scores"]["threshold"], p["scores"]["before and after"], p["scores"]["boosted trees"], both["flood"], both["water"])) if p["in_the_score"] else [""] * 6)]))
    js = f"""
const box=document.getElementById('facts');let pic=null;
const show=i=>{{const p=DATA[i];if(pic)map.removeLayer(pic);pic=L.imageOverlay('maps/'+p.id+'.png',p.box,{{opacity:.8,alt:'Flood map of '+p.name}}).addTo(map);map.fitBounds(p.box,{{animate:false}});
document.getElementById('key0').hidden=!!p.later;document.getElementById('key1').hidden=!p.later;box.innerHTML=tip(p.facts).replaceAll('<br>',' &nbsp;·&nbsp; ')}};
document.getElementById('go').addEventListener('change',e=>show(+e.target.value));show({first});
"""
    options = ["".join(f'<option value="{i}"{" selected" if i == first else ""}>{d["name"]}, {d["facts"]["Flood"]}</option>' for i, d in enumerate(data) if ("later" in d) == new) for new in (False, True)]
    choose = f'<optgroup label="Against the official record">{options[0]}</optgroup><optgroup label="Winter 2025/26, against a satellite photo">{options[1]}</optgroup>'
    u, c, r, n = m["unseen"], m["copernicus"], m["records"], w["by_flood"]
    best, lead, strict = "U-Net, as shipped", w["lead_over"]["threshold"], w["by_flood_with_unsure_ground_as_dry"]["U-Net, as shipped"]
    few, every = w["little_water_added_together"], w["by_flood_every_place"][best]
    page = render(
        title="What was under water? Radar maps of England's floods, checked against the official record",
        lede="Satellite radar sees through cloud and at night. A small neural network, tested on floods it had not seen, turns it into a map of open flood water. "
        'Radar cannot see water between buildings or under trees, so dry on this map does not mean dry on the day. See <a href="https://github.com/air-and-flood-consultants/flood-radar-england#limits">the limits</a> '
        'and <a href="https://github.com/air-and-flood-consultants/flood-radar-england/blob/main/docs/METHOD.md">the method</a>.'
        f'</p><p class="lede" style="max-width:none"><label>Flood <select id="go" style="font:inherit;padding:4px 8px;max-width:100%">{choose}</select></label><br><span id="facts" style="font-size:14px"></span>',
        tiles=[
            (f"{100 * n[best]['overlap']:.0f}%", f"overlap with satellite photos on {w['floods']} floods of winter 2025/26, after the network was built. In the first test, on floods of 2019 to 2024, it was {100 * u[best]['overlap']:.0f}%. With the {few['places']} places of little water counted too, it is {100 * every['overlap']:.0f}%"),
            (f"{r['water_there_km2']:.0f} km²", f"of open flood water in {len(r['places_with_no_outline'])} places where England's open flood record has no outline for that flood"),
            ("Under a minute", "to map a 10 km square around any inland postcode in England yourself. The radar archive starts in October 2014"),
        ],
        data=data,
        map_js=js,
        legend_html=f'<div id="key0">{legend(KEY)}</div><div id="key1" hidden>{legend(LATER_KEY)}</div>',
        body=f"<h2>Does it still work on floods that came after it was built?</h2><p class='lede'>The map does less well on later floods. We fixed a rule for choosing floods of winter 2025/26 before we opened any picture, and changed nothing in the network. On average over {w['floods']} floods at {w['places_in_the_score']} places, the overlap with a satellite photo was {100 * n[best]['overlap']:.0f}%, against {100 * u[best]['overlap']:.0f}% in the first test. "
        f"It ran from {100 * w['by_place'][best]['worst']:.0f}% to {100 * w['by_place'][best]['best']:.0f}% at those places. With the {few['places']} places of little water counted too, it is {100 * every['overlap']:.0f}%. If ground the photo could not settle counts as dry, it is {100 * strict['overlap']:.0f}%. With so few places, we cannot be sure that this map beats the plain threshold or the Copernicus service.</p>"
        + bars([
            ("Split the picture in two (Otsu)", n["Otsu split"]["overlap"], True), ("Darker than usual", n["before and after"]["overlap"], True), ("Copernicus, flood layer", w["copernicus"]["flood"]["by_flood"]["overlap"], True), ("Darker than a threshold", n["threshold"]["overlap"], True), ("Boosted trees", n["boosted trees"]["overlap"], True),
            ("Copernicus, all open water", w["copernicus"]["water"]["by_flood"]["overlap"], True), ("U-Net (this map)", n[best]["overlap"], False),
        ])
        + "<h2>The later floods, place by place</h2><p class='lede'>The worst of the places scored was the Fens. The Ouse Washes there looked like open water in the winters before as well, so to a map that looks for change the water was nothing new. Rougher water on the day made it worse. "
        + f"The {few['places']} places with under 1 km² of flood water in the photo are listed without scores and not counted in the {100 * n[best]['overlap']:.0f}%. Added together, only {100 * few['right']:.0f}% of the water this map showed there was water in the photo. So do not lean on it for a small flood.</p>"
        + table(["Place and flood", "Photo, km²", "Map, km²", "This map", "Threshold", "Darker than usual", "Trees", "Copernicus flood", "Copernicus water"], [x for *_, x in sorted(later)])
        + "<h2>What the water met</h2><p class=\"lede\">Eleven places in seven floods. A road on a bridge or bank above the water counts too. Residents are those of postcodes within 100 m. Rural postcodes are large, so not all of them live beside the water. Outlines are the Environment Agency's for that flood.</p>"
        + table(["Place and flood", "Water, km²", "Outlines", "Inside them", "Main roads, km", "Residents"], met)
        + f"<h2>The first test: which method maps an unseen flood best?</h2><p class='lede'>Floods of 2019 to 2024, each mapped by a network that had not seen it. Overlap with a satellite photo from the same day or the day either side, averaged over five floods. Longer is better. Ground the photo could not settle, such as wet mud, is left out. If it all counts as dry, this map scores {100 * m['unseen_with_unsure_ground_as_dry']['U-Net, as shipped']['overlap']:.0f}%.</p>"
        + bars([
            ("Split the picture in two (Otsu)", u["Otsu split"]["overlap"], True), ("Copernicus flood service", c["overlap"], True), ("Darker than a threshold", u["threshold"]["overlap"], True), ("Darker than usual", u["before and after"]["overlap"], True),
            ("Boosted trees", u["boosted trees"]["overlap"], True), ("U-Net (this map)", u["U-Net, as shipped"]["overlap"], False),
        ])
        + "<h2>The first test, place by place</h2><p class=\"lede\">Overlap is the water both agree on as a share of the water either shows. The last two places were an exam, opened after every choice was made. North of York the photo was taken 29 hours after the radar, while the water was going down.</p>"
        + table(["Place and flood", "Threshold", "Darker than usual", "Boosted trees", "This map", "Copernicus"], scores),
        footer="A first look from open data, not a flood survey or a flood risk assessment. Contains modified Copernicus Sentinel data 2017 to 2026. Heights: Copernicus DEM, produced using Copernicus WorldDEM-30 &copy; DLR e.V. 2010-2014 and "
        "&copy; Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. Land cover: &copy; ESA WorldCover project 2021. &copy; Environment Agency copyright and/or database right 2026. All rights reserved. "
        "Contains OS data &copy; Crown copyright and database right 2026. Contains Royal Mail data &copy; Royal Mail copyright and database right 2026. Source: Office for National Statistics licensed under the Open Government Licence v3.0. "
        "Built by Air &amp; Flood Consultants. Code: Apache 2.0.",
        centre=(52.1, -2.1),
        zoom=10,
    )
    (ROOT / "docs/index.html").write_text(page)
    print(f"docs/index.html {len(page) / 1e3:.0f} kB, pictures {sum(f.stat().st_size for f in (ROOT / 'docs/maps').glob('*.png')) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
