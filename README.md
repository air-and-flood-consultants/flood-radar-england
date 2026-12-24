# flood-radar-england

**What was under water that day, and is it on record?**

After a flood, somebody has to say where the water was. Aerial photos are rare, the flood is often gone before anyone can measure it, and the
sky is usually cloudy. Radar satellites see through cloud and at night, and their archive goes back to October 2014.

Give this tool a postcode in England and a date. It maps the open flood water on the nearest radar pass, says which main roads it met and how
many people live beside it, and checks how much of it is in the Environment Agency's open flood record.

**How far to trust it: less on later floods than in our first test.** On floods of winter 2025/26, which came after it was built, its map and a
satellite photo overlapped by **56%, not 72%**. At the five places scored it ran from 32% to 77%. With the five places of little water counted too,
it is 42%. Do not lean on it for a small flood: at those five, only 36% of the water it mapped was water in the photo. It can also miss water on land that
floods most winters. [See the later test](#does-it-still-work-on-later-floods).

- A **flood risk officer** at a county or unitary council uses it for a flood investigation (a section 19 report), or to add a missing outline.
- An **emergency planner** asks which main roads met water.
- A **developer, architect or flood consultant** asks whether a field has been under water since 2014.
- A **community flood group** wants evidence of what they saw.

[Open the demo map](https://air-and-flood-consultants.github.io/flood-radar-england/) · [Method](docs/METHOD.md) ·
[Data and licences](DATA-LICENCES.md)

## What we found

**In the first test, each method mapped five floods of 2019 to 2024 that it had not seen**, at nine places, and we compared the maps with satellite photos from the same day or the
day either side. *Overlap* is the water both agree on, as a share of the water either shows.

| Method | Overlap | Share of its water that was right | Share of the water it found |
|---|---|---|---|
| Split the picture in two (Otsu, the textbook method) | 2% | 2% | 97% |
| Copernicus flood service, where it says it can tell | 33% | 98% | 33% |
| Darker than a threshold | 46% | 70% | 59% |
| Darker than usual | 54% | 76% | 64% |
| Boosted trees | 68% | 83% | 79% |
| U-Net, a small neural network | 73% | 86% | 83% |
| **U-Net, tidied up (used here)** | **72%** | **88%** | **79%** |

These scores leave out ground that the photo could not settle, such as wet mud and flooded grass. If all of that counts as dry, our map scores 65%,
78% and 79%. The order of the methods stays the same.

- **The textbook method fails here.** It needs a picture that is a good part water. Even in a big flood, most of an English county is dry. In
  the dry month below it called three quarters of the land water.
- **The network rarely cries wolf.** In February 2023, the driest February in England for 30 years, it wrongly mapped 0.5 square km of water
  for every 1,000 it looked at. The threshold wrongly mapped 9.4.
- **It makes more mistakes in summer.** In July 2025, after the driest spring in England for more than a century, the same test gave 3.1.
  One pass can show water in fields where there is none, while another pass within four days shows nothing. For dates from April to October
  the tool says so, and you should map a second pass too.
- **The Copernicus service plays safe.** Almost all it maps is right, but it missed two thirds of the water in the photos. Ours was trained on
  English floods and has an easier job than a service for the whole world.
- **The exam was mixed.** We kept two more floods closed until every choice was made. On the Somerset Levels in January 2023 the overlap was
  84%. North of York in February 2022 it was only 26%, and Copernicus did slightly better with 29%. There the photo came 29 hours after the
  radar, while the water was going down, so we think much of the gap is real change. [We set out the evidence](docs/METHOD.md#the-exam).
- **Two thirds of the water is not on record.** 68% of what we mapped lies outside every outline in the Environment Agency's open data. In five
  of the nine places it has no outline at all for that flood, and those places hold 145 of the 290 square km. Where there are outlines, 65% of
  the water is inside them. The record can take months to be updated, and councils may hold their own.
- **98% of the mapped water is inside Flood Zones 2 and 3**, which the network was never shown.

## Does it still work on later floods?

Less well. The first test used floods of 2019 to 2024. We wanted to know about floods that came after the tool was built, so we
[fixed a rule for choosing them](docs/METHOD.md#a-later-winter) before we opened any picture of winter 2025/26. We took the ten 50 km squares with
the largest share of their river gauges running high and a clear photo within a day of the radar. (The rule said "the most gauges". Our program
ranked by share. A count would have picked five other squares, which we have not tested.) [Every square is listed](docs/WINTER_FLOODS.md), with the
reason it was taken or dropped. We changed nothing in the network.

In five of the ten places the photo showed under 1 square km of flood water, too little to score fairly. The rule left them out in advance.
The other five, in three floods, gave this:

| Method, winter 2025/26 | Overlap | Share of its water that was right | Share of the water it found |
|---|---|---|---|
| Split the picture in two (Otsu) | 1% | 1% | 99% |
| Darker than usual | 43% | 70% | 55% |
| Copernicus, flood layer | 45% | 93% | 46% |
| Darker than a threshold | 48% | 77% | 56% |
| Boosted trees | 48% | 78% | 58% |
| Copernicus, all open water | 51% | 78% | 59% |
| **U-Net, tidied up (used here)** | **56%** | **82%** | **64%** |

- **With the five places of little water counted too, our 56% is 42%**, from 0% to 77% by place. At those five, added together, only 36% of the water it
  mapped was water in the photo (0.76 of 2.12 square km). Some of the photos were up to 31 hours from the radar, which may explain part of it.
- **It still came first on average, but we cannot be sure it is better than the plain threshold or the Copernicus service.** Where each place counts
  once, its lead over the threshold could be anywhere from 6 points behind to 29 points ahead. The threshold did better in the Fens and in Dorset.
  If every square km counts once, the Fens hold most of the water, and our map comes behind: 40%, against 46% for the threshold and 53% for
  Copernicus, all open water.
- **The worst of the five was the Fens, with 32%.** The Ouse Washes looked like open water in the winters before as well. The map looks for change, so it missed most of the
  water there. The same network finds 71% of it if we paint that ground dry in
  the pictures of other winters, and 1% as it was. Rougher water on the day made it worse. The tool now warns you where the ground looked like open water in other years too.
- **The Fens are only a small part of the reason.** Without them the figure would be 58%. Kent and Dorset scored 40% each. The Teme scored 77% and the
  Witham 76%, as good as the average place in the first test. [METHOD](docs/METHOD.md#a-later-winter) goes through them.
- If ground the photo could not settle counts as dry, our map scores 52%, 73% and 64%.

## Use it

Not a programmer? The [demo map](https://air-and-flood-consultants.github.io/flood-radar-england/) needs nothing installed. The rest is for
whoever looks after your data. You need [Python](https://www.python.org/downloads/) 3.10 or later and
[Git](https://git-scm.com/downloads). Type the commands into a terminal (Terminal on a Mac, PowerShell on Windows).

First make a private space for the tool, so it cannot disturb anything else, and step into it. On a Mac or Linux:

```bash
python3 -m venv floods && source floods/bin/activate
```

On Windows:

```powershell
py -m venv floods
Set-ExecutionPolicy -Scope Process RemoteSigned
floods\Scripts\activate
```

Each time you open a new terminal, step into it again: `source floods/bin/activate` on a Mac or Linux, or the last two lines above on Windows.

Then install it:

```bash
python -m pip install git+https://github.com/air-and-flood-consultants/flood-radar-england
```

**When did the radar look?** Give a postcode, or latitude and longitude, and two dates:

```bash
flood-radar passes GL20 5TT --from 2024-01-03 --to 2024-01-14
```

**What was under water?** It uses the pass closest to your date, and takes 10 to 60 seconds. `--save` writes a map you can open in a browser,
and files for QGIS or ArcGIS:

```bash
flood-radar map GL20 5TT --date 2024-01-09 --save maps
```

For Tewkesbury in January 2024, after Storm Henk, it prints this and more:

```text
GL20 5TT, 10 km across, radar pass 2024-01-09 06:23 UTC
Open flood water: 15.15 square km. 6% of the area is built up and was not mapped.
Main roads with water in the same 20 m square: B4213 (200 m), A38 (80 m).
Postcodes within 100 m of the water: 78, with 1,831 residents in 2021. Rural postcodes can be large.
Official record: no outlines for this flood here. None of the mapped water is on record in the Environment Agency's open data.
0% of the mapped water is outside Flood Zones 2 and 3.
```

Use `--km` for a wider or narrower area (2 to 30 km across), and `--orbit` to choose another pass.

**How good is it?**

```bash
flood-radar tests
```

Add `--json` to any of them for the full answer.

**From an AI assistant.** The tool also runs as an MCP server, so an assistant can answer the same three questions:

```bash
python -m pip install "flood-radar-england[mcp] @ git+https://github.com/air-and-flood-consultants/flood-radar-england"
```
```json
{"mcpServers": {"flood-radar": {"command": "/full/path/to/floods/bin/flood-radar-mcp"}}}
```

Put the real path in. `which flood-radar-mcp` prints it on a Mac or Linux, and `where.exe flood-radar-mcp` on
Windows, where each `\` has to be written as `\\`.

It needs an internet connection, because it reads the radar pictures live. It sends the open data services the corners of your area and the
dates, and nothing else.

## What is new here

Mapping floods from radar is not new. The European Union's
[Global Flood Monitoring](https://global-flood.emergency.copernicus.eu/technical-information/glofas-gfm/) service does it for every
Sentinel-1 picture in the world, free and within hours. If you need a map during a flood, start there. A
[Newcastle University thesis](https://theses.ncl.ac.uk/jspui/handle/10443/4929) mapped floods in Britain from the same satellites, and there are
many research networks, such as [RWVUNet](https://github.com/aj1365/RWVUNet).

We did not find an open tool that does these three things for England:

1. lets anyone type a postcode and a date, back to 2014, and get a map with roads and people on an ordinary laptop, with no account;
2. says how much of that water is in England's open flood record, and how much lies outside the planning flood zones;
3. publishes its score on English floods it had not seen, next to a simple rule and the Copernicus service.

If you know of one, please open an issue and we will link to it.

## Limits

- **It sees open water only.** Water between buildings, under trees and under tall crops is missed, and built-up land is left out. An empty map
  does not mean that nobody was flooded.
- **It shows the moment the satellite passed.** That can be hours or days from the peak. From January 2022 to spring 2025 only one satellite was
  working, and gaps of several days are normal.
- **It is weak on small floods.** Where the photo showed under 1 square km of water in a 50 km square, about two thirds of what it mapped, added over
  five places, was not water in the photo.
- **It can miss water on land that floods most winters**, such as the Ouse Washes. It compares the picture with the same weeks of other years. The tool gives a
  warning where the ground looked like open water then too. That can also be tarmac or smooth bare ground.
- **Not only floods look dark.** Frozen or very smooth wet ground can pass for water.
- **A road in the list may be on a bridge or bank above the water.** Check before you say it was closed. The two sides of a dual carriageway are
  counted separately. Minor roads are not included.
- **The people count is for whole postcodes** within 100 m of the water. Rural postcodes are large. It does not say that a home flooded.
- **"Not on record" means not in the Environment Agency's open data.** That record can take months to be updated, and your council may hold
  outlines that are not in it.
- **Patches under one hectare are dropped.** So are rivers and lakes as mapped in 2021. A new lake or quarry looks like a flood.
- **The truth we test against is a satellite photo.** It has the same blind spots as radar: neither sees under trees or between buildings.
- **Not tested on the coast.** Beaches, mud and salt marsh look like water to radar. The tool leaves out ground that the usual high tide covers,
  where it is 500 m wide or more, and gives a warning near the sea. Wet sand and marsh can still show as flood water.
- **Five floods are few to learn from.** All were between November and early March. It has not been tested on a summer flood or on snow. When we tried a photo with snow on the ground, we could not tell water from melting snow, so we left it out.
- It is a first look, not a survey, a flood risk assessment or a warning service.

## Rebuild it

`data/` holds the network and the tables the tool needs. To rebuild them, run these in order. The first step reads several GB over the network
and keeps about 1.3 GB. The later winter adds 0.8 GB. Training takes about 25 minutes on a laptop with an Apple or NVIDIA graphics chip, and longer without.

```bash
git clone https://github.com/air-and-flood-consultants/flood-radar-england
```
```bash
cd flood-radar-england
```
```bash
python -m pip install -e ".[build,mcp,test]"
```
```bash
python scripts/fetch_scenes.py --raw <folder>
```
```bash
python scripts/fetch_scenes.py --raw <folder> --dry
```
```bash
python scripts/fetch_scenes.py --raw <folder> --exam
```
```bash
python scripts/fetch_official.py --raw <folder>
```
```bash
python scripts/fetch_gfm.py --raw <folder>
```
```bash
python scripts/fetch_places.py --raw <folder>
```
```bash
python scripts/build_data.py --raw <folder>
```
```bash
python scripts/train.py --raw <folder>
```
```bash
python scripts/evaluate.py --raw <folder> --exam
```
```bash
python scripts/choose_floods.py --raw <folder> --gauges
```
```bash
python scripts/choose_floods.py --raw <folder>
```
```bash
python scripts/fetch_scenes.py --raw <folder> --winter
```
```bash
python scripts/score_winter.py --raw <folder>
```
```bash
python scripts/score_winter.py --raw <folder> --why
```
```bash
python scripts/check_passes.py
```
```bash
python scripts/make_map.py --raw <folder>
```
```bash
pytest
```

## Licence

Code: Apache 2.0. Data: see [DATA-LICENCES.md](DATA-LICENCES.md). Built by
[Air & Flood Consultants](https://www.airandfloodconsultants.co.uk).
