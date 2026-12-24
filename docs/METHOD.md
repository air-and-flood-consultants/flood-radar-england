# Method

## In one paragraph

We take one Sentinel-1 radar picture of the flood and the middle of six pictures of the same ground, from the same orbit, at the same time of
year in the two years before. Open water is smooth, so it sends the radar signal away and looks dark. A small neural network looks at both
pictures and at the shape of the land, and gives each 20 m square a chance of being water. We take away rivers, lakes and built-up land, drop
patches under one hectare, and what is left is the map.

## The radar pictures

Sentinel-1 level 1 pictures (IW GRD, VV and VH) come from Microsoft's Planetary Computer, which needs no account. For each one we:

1. turn the raw numbers into brightness (sigma nought) with the calibration table in the file;
2. average the 10 m pixels two by two, which halves the graininess;
3. find where each 20 m square of the National Grid lies in the picture. Radar measures distance, so high ground appears nearer to the
   satellite than it is. We correct for that with the picture's own 200 or so tie points and the ground height;
4. turn brightness into decibels.

We do not remove thermal noise or correct brightness for slope. Slopes are given to the network instead.

## The truth we test against

Nobody publishes a full outline of an English flood on the day. We use Sentinel-2 photos from the same day as the radar or the day either side, wherever the sky was
clear. A square is **water** when its MNDWI (green against shortwave infrared) is above 0.2 and it is dark in both infrared bands. Squares with
an MNDWI between -0.1 and 0.2 are **unsure**: wet mud, flooded grass or a mix. They are left out of the scores. We use only squares that the
photo's own classification calls plants, bare ground or water. Cloud, shadow, snow and "unclassified" are left out, and so are rivers, lakes and
built-up land.

This truth is not perfect. A photo shows open water, as radar does, so both miss water under trees and between buildings. Where radar and photo
are a day apart, the water has moved.

**We changed this once after seeing results.** The first set had the River Dee in January 2021. Every method, and the Copernicus service, found
about a tenth of its "water". The photo explained why: a third of the clear ground was snow, and melting snow and cloud shadow had passed for
water. We took the Dee out, put the Nene in November 2024 in its place, and stopped using "unclassified" squares everywhere, because on the
Severn those were cloud shadow too. We then trained and tested everything again. The two exam floods had not been opened. The second change
helps our score: with the "unclassified" squares put back, the shipped map's overlap is 68% and not 72%.

## The places

| Place | Flood | Radar | Photo |
|---|---|---|---|
| River Don, Doncaster and Fishlake | November 2019 | 19 Nov 2019, 06:22, orbit 154 | 18 Nov 2019 |
| River Aire, Leeds to Selby | February 2020 | 27 Feb 2020, 17:49, orbit 132 | 26 Feb 2020 |
| River Severn, Shrewsbury | February 2020 | 29 Feb 2020, 06:22, orbit 154 | 29 Feb 2020 |
| River Trent, Newark | February 2020 | 1 Mar 2020, 06:14, orbit 81 | 2 Mar 2020 |
| Great Ouse, Buckingham to Milton Keynes | November 2023 | 5 Nov 2023, 06:15, orbit 81 | 5 Nov 2023 |
| River Trent, Nottingham and Newark | January 2024 | 9 Jan 2024, 06:23, orbit 154 | 9 Jan 2024 |
| River Thames, Oxford | January 2024 | 9 Jan 2024, 06:23, orbit 154 | 9 Jan 2024 |
| Rivers Severn and Avon, Tewkesbury and Worcester | January 2024 | 9 Jan 2024, 06:23, orbit 154 | 9 Jan 2024 |
| River Nene, Wellingborough to Peterborough | November 2024 | 26 Nov 2024, 17:50, orbit 132 | 26 Nov 2024 |

Each is about 50 km across. For every one we also took a picture from the same orbit in two dry spells: mid February 2023 and early July 2025. Whatever a method calls flood water there is a false alarm.

## The methods

1. **Otsu split.** Find the brightness that best divides the picture into two groups, and call the dark group water. This is the usual textbook
   method. It needs a picture where water covers a good share, and an English flood rarely does.
2. **Threshold.** Average over 100 m. Water is anything darker than a fixed level.
3. **Before and after.** Darker than a fixed level, and at least so much darker than usual.
4. **Boosted trees.** 200 small decision trees that look at one square at a time: the six layers below, and radar averages over 60, 100 and
   220 m.
5. **U-Net.** A small neural network (about 390,000 numbers) that looks at a square together with what lies around it.

The six layers are the radar brightness now (VV and VH), how much darker each is than usual, height above the lowest ground within 1 km, and slope.
The network learns from patches 2.6 km wide, half of them centred on flood water, with each flood shown equally often. Patches are turned and
flipped at random. It trains for 1,500 steps, which takes about three minutes on a laptop. We did not
compare other sizes or settings.

The network that ships is stored as plain numbers and runs without any deep learning software. A test checks that it still gives the right answer.

## How we tested

**Unseen floods.** We leave out one whole flood at a time. The other four floods train every method and set every level and cut-off. Some river
valleys flooded more than once in our set, so we also blank out the ground of the test places in the training pictures. A method is never tested
on a flood or on ground that it learned from.

**The scores.** *Overlap* is the area both the map and the photo call water, divided by the area either calls water. *Right* is the share of the
mapped water that was water. *Found* is the share of the photo's water that was mapped. We score each flood as a whole and average over the five
floods.

**The result, averaged over five unseen floods:**

| Method | Overlap | Right | Found | Overlap on its worst flood |
|---|---|---|---|---|
| Otsu split | 2% | 2% | 97% | 0% |
| Threshold | 46% | 70% | 59% | 27% |
| Before and after | 54% | 76% | 64% | 35% |
| Boosted trees | 68% | 83% | 79% | 57% |
| U-Net | 73% | 86% | 83% | 57% |
| U-Net as shipped | 72% | 88% | 79% | 52% |
| Copernicus service, where it says it can tell | 33% | 98% | 33% | 5% |

"As shipped" is the U-Net after we take away rivers, lakes, built-up land and patches under one hectare. That makes the map tidier and loses
a little real water.

**The unsure ground matters.** The scores above leave it out. If every unsure square counts as dry, the shipped map is 65% overlap, 78% right and
79% found. The other methods lose less (threshold 45%, before and after 51%, boosted trees 62%, Copernicus 32%), but the order of the methods stays the same.

**Place by place, overlap:**

| Place | Threshold | Before and after | Boosted trees | U-Net | As shipped | Copernicus |
|---|---|---|---|---|---|---|
| River Don, Doncaster and Fishlake, November 2019 | 57% | 64% | 68% | 76% | 74% | 54% |
| River Aire, Leeds to Selby, February 2020 | 49% | 62% | 77% | 81% | 82% | 18% |
| River Severn, Shrewsbury, February 2020 | 46% | 65% | 83% | 86% | 84% | 25% |
| River Trent, Newark, February 2020 | 54% | 61% | 74% | 82% | 81% | 39% |
| Great Ouse, Buckingham to Milton Keynes, November 2023 | 27% | 35% | 61% | 57% | 52% | 5% |
| River Trent, Nottingham and Newark, January 2024 | 60% | 62% | 58% | 75% | 75% | 66% |
| River Thames, Oxford, January 2024 | 39% | 58% | 76% | 81% | 80% | 41% |
| Rivers Severn and Avon, Tewkesbury and Worcester, January 2024 | 66% | 80% | 90% | 93% | 93% | 74% |
| River Nene, Wellingborough to Peterborough, November 2024 | 38% | 37% | 57% | 67% | 66% | 15% |

The boosted trees did better than the U-Net on the Great Ouse in November 2023, where the photo shows only 1 square km of flood water. On every
other place the U-Net did best. The levels the rules chose were steady: the threshold was -16 decibels in all but one test, where it was -15.5.

## The exam

We kept two floods in new places closed until every choice above was made: the rivers north of York in February 2022, and the Somerset Levels in
January 2023. Then we ran the network that ships on them, once. (We have run the same step again since, after changes to how the records, the
shore and distances are counted. The network and every level stayed the same, and no score moved by more than 0.2 points.)

| Overlap | North of York | Somerset Levels |
|---|---|---|
| Otsu split | 0% | 67% |
| Threshold | 22% | 79% |
| Before and after | 22% | 78% |
| Boosted trees | 23% | 82% |
| U-Net as shipped | 26% | 84% |
| Copernicus service | 29% | 58% |

**Somerset** is a clear pass: 93% right and 90% found. With unsure ground counted as dry, its overlap is 74%.

**York is a poor score for every method**, and the Copernicus service did a little better than ours there. On the ground that could
be compared, the map shows 4.2 square km of water and the photo 1.7. (The whole map shows 9.1.) We think most of the gap is time. The photo was taken 29 hours after the radar, while
the flood was draining. Of the extra water, 84% lies within 200 m of water in the photo, where only 2% of the dry ground does. All but 0.3% of
the mapped water is inside Flood Zones 2 and 3. That is our reading and not a proof. A better exam would have had both pictures on one day.

## A later winter

This test uses floods of winter 2025/26, which came after every flood the network learned from. The network, its cut-off and every rival's level
stay as they were. **We fixed the rule below, and saved it, before we opened any picture of that winter.** We set its levels by looking at what
the river gauges had said at the eleven places used before, where at least 53% of gauges ran high, and on four days without a flood, where at
most 8% did.

1. **Squares.** Every 50 km square of the National Grid with at least 80% of its area in England.
2. **Days.** A radar pass over the whole square from 1 November 2025 to 15 March 2026, and a photo from the same day or the day either side.
3. **Flood.** At least five Environment Agency flow gauges in the square, and at least half of them ran high in the seven days up to the radar pass.
   High means a daily mean flow above the level passed on 2% of days from October 2015 to September 2025.
4. **Clear sky.** At least 625 square km, a quarter of the square, that the photo's own classification calls plants, bare ground or water, on ground outside
   the nine boxes the network learned from. No more than 1% snow. At this step we count only the total. We do not look at how much is water.
5. **One day for each square.** A photo from the same day as the radar comes first, then the most gauges running high, then the most clear ground.
6. **At most ten squares**, those with the most gauges running high.
7. **Scoring.** Ground inside the nine boxes the network learned from is never scored. The main figure is made as in the first test: each flood
   counts once, and a flood is named by the month of the radar pass. We also give the average where each place counts once.
8. **Too little water.** Where the photo shows under 1 square km of flood water, an overlap says little. Such a place is left out of the main figure,
   but it is listed with what was mapped, and we give the average with it counted too.
9. If fewer than three places qualify, there is no test.

**Where the program and the rule differ.** The rule above stands as we saved it. Steps 5 and 6 say "the most gauges running high". The program ranked by the share
of a square's gauges that ran high, not by their number, and we saw this only after the scores were known. By number, five of the ten squares would be
the same and five would be others: two in Devon and Cornwall, one around Sheffield and Derby, one around Northampton and one in Hampshire and
Wiltshire. Of the five places in the main figure, the Fens, the Teme and Dorset would not have been picked. We have not tested the five others, so
we do not know what they would have scored.

**What we took.** The program looked at 43 squares. 33 fitted, and the ten with the largest share of their gauges running high were taken. [Every square is
listed](WINTER_FLOODS.md), with its day and the reason it was taken or dropped. Five of the ten had at least 1 square km of flood water in the photo.
They are the main figure: three floods, in January, February and March 2026. Some of the ten squares overlap boxes the network learned from, and that part is not scored. A strip 5 km wide at the western edge of the Dorset square was in the exam of
January 2023, so that part is a new date and not a new place. Many gauges running high did not always mean much open water on the day of a clear photo.

**The result, averaged over the three floods:**

| Method | Overlap | Right | Found | Overlap on its worst flood |
|---|---|---|---|---|
| Otsu split | 1% | 1% | 99% | 0% |
| Before and after | 43% | 70% | 55% | 28% |
| Copernicus, flood layer | 45% | 93% | 46% | 27% |
| Threshold | 48% | 77% | 56% | 31% |
| Boosted trees | 48% | 78% | 58% | 31% |
| Copernicus, all open water | 51% | 78% | 59% | 36% |
| U-Net as shipped | 56% | 82% | 64% | 33% |

The two Copernicus layers are scored only where the service says it can tell. On that same ground our map has 57%.

- **It is a clear drop from 72%.** Where each place counts once, it is 53%, against 76% in the first test. Drawing the five places again at random puts that average
  between 37% and 70% in 95 of 100 draws. With five places, that range is rough.
- **The order of the methods is not settled.** By the same draws, our lead over the plain threshold is anywhere from 6 points behind to 29 points ahead, and over the Copernicus layer
  of all open water anywhere from 10 points behind to 24 points ahead. In the Fens the threshold and that layer did better than our map. In Dorset the threshold,
  the before and after rule, the trees and the Copernicus flood layer did.
- **It rests on few places.** If one place is left out, whichever it is, the figure is from 46% to 62%. March is a single place with 1.4 square km of water.
- With unsure ground counted as dry, our map scores 52%, 73% and 64%.
- **With the five places of too little water counted too, it is 42% by flood and 35% by place**, from 0% to 77%. At those five, added together, the map showed 2.12 square km of water
  and 0.76 of that, 36%, was water in the photo. It found 29% of the 2.61 square km there. Their overlap is 19%. An overlap on so little water is partly chance, and the Cheshire
  photo was taken 31 hours from the radar, but nobody should lean on the map for a small flood.
- **The cut-off of 1 square km matters, and it gives the highest figure of those we tried.** With the least water at 0.5 or 0.75 square km the figure is 42%, at 1.5 or 2 it is 46%. We fixed 1 square km
  before we opened any picture, so it stays.
- **The Fens hold most of the water.** If every square km counts once over the five places, our map has 40%, the threshold 46% and the Copernicus layer of all open water 53%.

**Place by place.** Water is in square km, on the ground that was compared. The last six columns are overlaps. The first five places are in the main figure.

| Place | Radar | Photo | Hours apart | Photo shows | Our map | Threshold | Before and after | Boosted trees | U-Net as shipped | Copernicus, flood | Copernicus, all water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Great Ouse and the Fens, St Neots to Chatteris | 13 Feb 2026 | 14 Feb | 17 | 19.61 | 7.17 | 50% | 28% | 30% | 32% | 24% | 59% |
| Rivers Teme and Severn, Ludlow to Worcester | 28 Jan 2026 | 28 Jan | 5 | 2.36 | 2.83 | 40% | 31% | 60% | 77% | 65% | 56% |
| Rivers Rother and Beult, Kent and East Sussex | 9 Jan 2026 | 10 Jan | 17 | 2.02 | 2.07 | 12% | 22% | 34% | 40% | 14% | 12% |
| Rivers Stour and Yeo, Dorset and Somerset | 15 Feb 2026 | 14 Feb | 19 | 1.57 | 2.86 | 44% | 45% | 40% | 40% | 46% | 39% |
| River Witham and the Wolds, Lincolnshire | 4 Mar 2026 | 4 Mar | 7 | 1.44 | 1.14 | 63% | 69% | 64% | 76% | 68% | 62% |
| River Avon, Stratford to Coventry | 24 Dec 2025 | 24 Dec | 5 | 0.95 | 0.01 | 0% | 0% | 2% | 0% | 1% | 3% |
| Rivers Chelmer, Colne and Stour, Essex | 16 Feb 2026 | 16 Feb | 5 | 0.84 | 0.51 | 23% | 27% | 36% | 42% | 32% | 31% |
| Rivers Windrush and Evenlode, Cotswolds | 13 Feb 2026 | 14 Feb | 17 | 0.48 | 1.21 | 7% | 21% | 19% | 18% | 13% | 9% |
| Rivers Bollin and Weaver, Cheshire and south Manchester | 20 Dec 2025 | 19 Dec | 31 | 0.34 | 0.20 | 9% | 4% | 9% | 22% | 20% | 7% |
| River South Tyne, Haltwhistle to Hexham | 14 Mar 2026 | 14 Mar | 7 | 0.01 | 0.19 | 0% | 0% | 3% | 3% | 0% | 1% |

**Why the Fens came out worst.** The missed water is mostly on the Ouse Washes, land beside the river that is kept for storing floods. Half of the flood water in the photo lay on ground
that was as dark as open water in the pictures from other winters too. Our map looks for change. There it found 5% of it, and 61% of the other water. That ground
holds 70% of the water it missed. The missed water was also brighter than usual, -15.6 decibels against -18.7, which is what wind on the water does.
To tell the two reasons apart, we took 8.7 square km of that ground, along the Ouse Washes, and changed one thing at a time in the pictures the network sees. It is the same
network.

| Pictures the network sees | Share of that water it finds |
|---|---|
| As they were | 1% |
| Water now as dark as in other winters | 0% |
| Ground dry in other winters | 71% |
| Both | 100% |

So the main reason is that the ground looked wet in other winters too. The brighter water made it worse. This is an explanation, not a score. (The 100% is rounded from 99.7%.) Without the Fens it would be 58%, so they explain only a small part of the drop.

**What the tool says now.** The map is unchanged. The tool adds up the ground that is not on the map but looked like open water in other years at the same time of
year: patches of at least one hectare, darker than -16 decibels, the level the threshold rule settled on in the first test. In the Fens square that is 10.5 square km, and
90% of what could be compared was water in the photo. In the other nine squares together it was 6.1 square km, and only 3% was water. The rest is
land such as tarmac and smooth bare ground. So the tool warns only from half a square km. We chose that level after seeing these numbers. It does not touch
the map or any score.

**The other places.** We looked at these after the scores were known, so they are readings and not tests.

- *Dorset and Somerset.* The map found 80% of the water, but only 44% of what it mapped was water in the photo, which was taken 19 hours before the radar. Of the extra
  water, 61% lies within 200 m of water in the photo, where only 1% of the dry ground does. Some of it is ground that looks very dark in the photo but does not
  pass our test for water.
- *Kent and East Sussex.* There were many small clouds, and the photo could not settle 11.8 square km, against 2.0 of clear flood water. The floods there are narrow strips.
- *Warwickshire, not in the main figure.* The map found none of the 0.95 square km. In the part we looked at, the photo's "water" was cloud shadow over built-up ground.

## Two dry spells

February 2023 was the driest February in England for 30 years. Spring 2025 was
[the driest in 132 years](https://www.gov.uk/government/news/national-drought-group-meets-after-driest-spring-in-132-years). We mapped the same nine
places in the middle of that February and in the first week of July 2025, each time against what is usual in that month. Any "flood water" is a false alarm, apart from the odd real pond.

| Square km wrongly mapped, for every 1,000 looked at | Winter | Summer |
|---|---|---|
| Otsu split | 755 | 679 |
| Before and after | 17.6 | 44.7 |
| Threshold | 9.4 | 31.0 |
| U-Net as shipped | 0.5 | 3.1 |

This test uses the network that ships. It learned from these places in flood, but it never saw these dry pictures.

**Summer is weaker, and it depends on the pass.** Most of the summer error comes from one morning, 3 July: the Trent at Newark had 19.0 and the
Great Ouse 5.9. No other place had more than 1.4. So we also mapped three squares of 10 km, near Tewkesbury, Newark and Buckingham, on every pass in
both spells. In winter none of the 18 maps showed more than 0.1 square km. In summer 5 of the 20 maps showed more than half a square km, and one showed
3.2. In all five cases another pass over the same place within four days showed less than 0.1. We do not know the cause. This is why the tool asks
for a second pass when the date is between April and October.

## Against Copernicus

The Copernicus Global Flood Monitoring service maps every Sentinel-1 picture in the world. We read its maps for the same passes. It has two layers,
flood water and all open water. We count the one that scores better, which was flood water (33% against 32%). We score it only where it says it can tell.

It plays safe: 98% of what it maps is right, but it finds only 33% of the water. On the same ground, our map scores 72%. The comparison
leans our way, because our network was trained on English winter floods, with the same kind of photo as truth. The service has to work everywhere, within
hours, with no training on the place.

## Against the official record

We compared the mapped water with the Environment Agency's Recorded Flood Outlines, as published on 23 December 2026. We count every outline for a flood
that began in the five weeks before the radar pass or three days after it. Only water in England is counted.

| Place | Flood | Mapped, km² | Outlines | Inside them | Outside Flood Zones 2 and 3 |
|---|---|---|---|---|---|
| River Don, Doncaster and Fishlake | November 2019 | 23.9 | 41 | 46% | 2% |
| River Aire, Leeds to Selby | February 2020 | 66.5 | 65 | 85% | 5% |
| River Severn, Shrewsbury | February 2020 | 18.9 | 0 | 0% | 1% |
| River Trent, Newark | February 2020 | 21.7 | 8 | 0% | 1% |
| Great Ouse, Buckingham to Milton Keynes | November 2023 | 4.9 | 0 | 0% | 4% |
| River Trent, Nottingham and Newark | January 2024 | 32.6 | 50 | 81% | 2% |
| River Thames, Oxford | January 2024 | 51.9 | 0 | 0% | 1% |
| Rivers Severn and Avon, Tewkesbury and Worcester | January 2024 | 52.3 | 0 | 0% | 0% |
| River Nene, Wellingborough to Peterborough | November 2024 | 17.0 | 0 | 0% | 1% |
| Rivers Ouse and Swale, north of York | February 2022 | 9.1 | 2 | 0% | 0% |
| Somerset Levels | January 2023 | 64.9 | 0 | 0% | 0% |

- 68% of the mapped water is outside every outline. Five of the nine places have no outline at all for that flood. They hold 145 of the 290 square km. A wider search, for any outline since
  2018, found none for those floods either.
- Where there are outlines, 65% of the mapped water is inside them.
- 98% of the mapped water is inside Flood Zones 2 and 3, which cover 21% of the ground in these places. The network was never shown those zones,
  so this is a separate sign that it maps water where water goes. It does look at height, so it leans towards low ground anyway.

A gap in the record does not mean that somebody made a mistake. The Environment Agency says that outlines can take months to add, and not every
flood is surveyed. The Lead Local Flood Authority may hold more.

## Roads and people

Main roads are the motorways and A and B roads with a number in OS Open Roads, cut into 20 m squares. We add up the length in squares that hold
mapped water. A road on a bridge or bank counts too, so this is a list to check, not a list of closed roads. The two sides of a dual
carriageway are counted separately. Minor roads are not included.

Residents are the 2021 census count for every postcode whose centre is within 100 m of mapped water. Postcodes in the countryside can be
kilometres wide, so some of these people live well away from it, and some near water are missed. It says nothing about whether a home flooded.

## Limits of the method

- **The floods are alike.** All were river floods in lowland England between November and early March.
- **No range on the scores of the first test.** With five floods, an honest one would be wide: the U-Net's overlap ran from 57% to 85% by flood.
- **Land that floods most winters** looks normal to a map that looks for change. [The later winter](#a-later-winter) shows what that costs.
  The other way round is not tested on real ground: in a made-up picture where a lake of 8 square km was there in other years and gone now, the network still
  called 3.4 square km of it flood water.
- **Built-up land is not mapped**, using the 2021 land cover map. In towns the radar signal bounces between walls and the ground, and water can look
  brighter instead of darker.
- **The coast is not tested.** Sand, mud and salt marsh look like water to radar. The tool leaves out ground that the usual high tide covers, where
  it is 500 m wide or more, and gives a warning within 3 km of the sea or an estuary. Salt marsh and wet beaches just above that line can still show.
- **Wind** roughens open water and makes it brighter. A windy pass will miss some.
- **Wet snow and ice** look dark. We have not tested on either.
- **The chance is not a probability.** The network's number is only used with its cut-off.

## Earlier work

- [Copernicus Global Flood Monitoring](https://global-flood.emergency.copernicus.eu/technical-information/glofas-gfm/) combines three methods and
  publishes within hours. Its [manual](https://extwiki.eodc.eu/gfm_assets/gfm4.0_pum_2025.pdf) sets out how it works. Its own target is an
  overlap of 70%.
- A [Newcastle University thesis](https://theses.ncl.ac.uk/jspui/handle/10443/4929) maps floods in Britain from Sentinel-1.
- [RWVUNet](https://github.com/aj1365/RWVUNet) is one of many research networks for flood mapping.
- Otsu (1979), "A threshold selection method from gray-level histograms". Ronneberger and others (2015), "U-Net".
- [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) is a well-known set of labelled pictures from around the world. It states no licence, so
  we did not use it.
