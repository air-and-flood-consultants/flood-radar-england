# Data, licences and attribution

The code is Apache 2.0. The tables in `data/` and the pictures in `docs/maps/` are derived from the open data below and are published under
the same terms as their sources, which allow commercial use with attribution. None needs an account or a key.

| Data | Publisher | Licence | Used for |
|---|---|---|---|
| [Sentinel-1 radar, level 1 GRD](https://planetarycomputer.microsoft.com/dataset/sentinel-1-grd) | European Union, Copernicus | [Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice): free, full and open | the flood maps |
| [Sentinel-2 photos, level 2A](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) | European Union, Copernicus | the same | the truth we train and test against |
| [Copernicus DEM, GLO-30](https://planetarycomputer.microsoft.com/dataset/cop-dem-glo-30) | European Union, Copernicus | [Copernicus DEM licence](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM): free, with the notice below | ground height |
| [WorldCover 2021, version 200](https://esa-worldcover.org/en/data-access) | European Space Agency | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) | rivers, lakes and built-up land |
| [Recorded Flood Outlines](https://environment.data.gov.uk/dataset/8c75e700-d465-11e4-8b5b-f0def148f590) | Environment Agency | Open Government Licence v3.0 | the official record |
| [Flood Map for Planning, Flood Zones](https://environment.data.gov.uk/dataset/04532375-a198-476e-985e-0579a0a11b47) | Environment Agency | Open Government Licence v3.0 | how much water lies outside Flood Zones 2 and 3 |
| [Global Flood Monitoring](https://global-flood.emergency.copernicus.eu/technical-information/glofas-gfm/) | Copernicus Emergency Management Service | free and open access; we publish its scores, not its maps | a rival to test against |
| [Hydrology data, daily river flow](https://environment.data.gov.uk/hydrology/) | Environment Agency | Open Government Licence v3.0 | choosing the floods of winter 2025/26 |
| [OS Open Roads](https://www.ordnancesurvey.co.uk/products/os-open-roads) | Ordnance Survey | Open Government Licence v3.0 | main roads |
| [Code-Point Open](https://www.ordnancesurvey.co.uk/products/code-point-open) | Ordnance Survey | Open Government Licence v3.0 | finding a postcode |
| [Census 2021, residents by postcode (P001)](https://www.nomisweb.co.uk/sources/census_2021_pc) | Office for National Statistics | Open Government Licence v3.0 | residents near water |
| [Countries, December 2024](https://geoportal.statistics.gov.uk/) | Office for National Statistics | Open Government Licence v3.0 | what is in England |

Attribution to keep if you reuse the tables or pictures:

> Contains modified Copernicus Sentinel data 2017 to 2026. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and
> Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. © ESA WorldCover project 2021 / Contains
> modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. © Environment Agency copyright and/or database right 2026.
> All rights reserved. Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal Mail copyright and database
> right 2026. Contains National Statistics data © Crown copyright and database right 2026. Source: Office for National Statistics licensed under
> the Open Government Licence v3.0.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus
WorldDEM-30.

The demo page and the saved web maps draw their background from OpenStreetMap tiles, © OpenStreetMap contributors. No OpenStreetMap data is in
the tables or the results.

## What the tool reads when you ask it something

The `map` command reads the radar pictures, ground heights and land cover for your area from Microsoft's
[Planetary Computer](https://planetarycomputer.microsoft.com/), and the official outlines and flood zones from the
[Environment Agency](https://environment.data.gov.uk/). It sends them the corners of the area and the dates, and nothing else.

## Where the build scripts keep the downloads

```
flood/scenes/, exam/, dry/, summer/, winter/    written by scripts/fetch_scenes.py, about 2.1 GB
flood/flow.parquet, gauges.csv                  written by scripts/choose_floods.py
flood/official/               written by scripts/fetch_official.py
flood/gfm/                    written by scripts/fetch_gfm.py
os/, ons/                     written by scripts/fetch_places.py, about 650 MB
```
