# Where the Price check lists come from, and how they were checked

## What each list is built from

| List | Source | Code |
|---|---|---|
| Make, Model | The training listings, minus names that cannot be identified | `src/main/compatibility.py`, `listable` in `src/main/vehicle_specs.py` |
| Year | Listing years for the car, kept inside the years it was built | `Compatibility.year_range` |
| Body type | Hand-written rules by model, with the years each body was sold | `body_styles` in `src/conf/vehicle_rules.json` |
| Fuel, Cylinders, Drive, Transmission | US EPA fuel economy data, by model year | `src/resources/vehicle_specs.json` |
| Heavy-duty trucks and big vans | Hand-written (EPA does not test most of them) | `manual` in `src/conf/vehicle_rules.json` |
| Order of the choices | How often sellers listed each value | `src/resources/compatibility.csv` |

## Sources

- **US EPA / Department of Energy**, `vehicles.csv.zip`,
  https://www.fueleconomy.gov/feg/download.shtml (model years 1984 onwards).
- **NHTSA vPIC API**, model lists by make and vehicle type (car, truck,
  multipurpose), https://vpic.nhtsa.dot.gov/api/ (cross-check only).
- **Web pages**, used to confirm the year ranges of body styles and engines,
  listed below.
- Rules not covered by a page above come from general automotive knowledge. They
  are the weakest part of the lists.

## Coverage

- 38 makes and 2,863 model names are offered.
- 248 names (2.5% of listings) are not listed: cut-off titles such as "altima 2"
  (from "Altima 2.5"), year numbers, brand fragments ("benz ml350") and vehicles
  the reference cannot identify (mostly commercial trucks and imports). They can
  still be typed under "Other (type the name)".
- Harley-Davidson (motorcycles), Datsun and Morgan are not offered as makes.
- 98.6% of listings belong to models with a hand-written body rule.
- NHTSA knows the model family for 89% of offered names (95% of listings).

## Cross-check results

`python -I experiments/research_cars.py vehicles.csv.zip <nhtsa folder>` writes
`reports/car_list_audit.csv`, one row per offered model.

- **NHTSA** disagrees on the broad vehicle type for 7 families (for example Fiat
  500L, Nissan Cube, Mazda CX-3, Lexus UX). All are small crossovers or tall
  hatchbacks that one source files as a car and the other as a utility vehicle.
- **EPA body-size columns** sometimes show a body the rules do not offer. These
  were reviewed: real bodies were added with their years (for example Camry
  coupe 1994-96); liftbacks counted as "hatchback" and old or odd entries were
  left out.
- **Every selectable combination** (41,517 paths across all models, three years
  each) passes the app's own consistency check.

## Pages used to confirm year ranges

| Rule | Confirmed by |
|---|---|
| Honda Accord coupe ended with 2017 | https://www.cars.com/articles/honda-drops-accord-coupe-for-2018-1420696242161 |
| Toyota Camry coupe 1994-96, wagon to 1996 | https://www.autoblog.com/2021/05/23/junkyard-gem-1994-toyota-camry-coupe/ and https://thetruthaboutcars.com/cars/down-on-the-junkyard/junkyard-find-1996-toyota-camry-wagon-44501020 |
| Honda Civic hatchback absent in the US 2006-2016 | https://www.thedrive.com/news/4853/a-first-look-at-the-2017-honda-civic-hatchback |
| Chevrolet Malibu Maxx hatchback 2004-07 | https://consumerguide.com/used/2004-07-chevrolet-malibu |
| Chevrolet Cruze hatchback 2017-19 | https://www.cargurus.com/research/compare/Ford-Focus-SE-Hatchback-vs-Chevrolet-Cruze-LT-Hatchback-FWD-t39402-t68158 |
| Ford Mustang hatchback to 1993 | https://en.wikipedia.org/wiki/Ford_Mustang_(third_generation) |
| Nissan Altima coupe 2008-13, Murano convertible 2011-14 | https://en.wikipedia.org/wiki/Nissan_Murano and https://www.jdpower.com/cars/history/nissan/altima |
| Subaru Legacy wagon ended in the US after 2007 | https://www.autoblog.com/2007/07/16/subaru-pares-down-legacy-outback-offerings-for-2008/ |
| BMW 3 Series wagon ended in the US after 2019 | https://www.autoblog.com/2018/12/10/bmw-3-series-wagon-dead-in-america/ |
| VW Jetta SportWagen to 2014, Golf SportWagen 2015-19 | https://www.carvana.com/buy/2014-volkswagen-jetta-sportwagen/ and https://gearpatrol.com/2019/07/18/volkswagen-killing-golf-sportwagen-alltrack-station-wagons-in-america/ |
| Chrysler 200 convertible 2011-14 | https://en.wikipedia.org/wiki/Chrysler_200 |
| Hyundai Elantra coupe 2013-14 | https://www.cars.com/articles/2014/08/hyundai-discontinues-elantra-coupe-for-2015 |
| Ford V10 left F-250/F-350 pickups after 2010 | https://www.dieselhub.com/gas/ford-6.8-triton-v10.html |
| Ford 3.2L Transit diesel 2015-19 | https://www.dieselarmy.com/features/there-was-a-power-stroked-diesel-ford-transit-van-yes-there-was/ |

## Known limits

- "AWD" and "4WD" are one value, as in the listings.
- Trims are separate model names because sellers listed them that way, and the
  model learned them that way.
- A listing of the same model can truthfully differ from these lists (a swapped
  engine, a conversion). Such a car can still be scored through the CSV upload,
  where it is marked rather than blocked.
- About 10.5% of real test listings are marked inconsistent, mostly body type and
  drive. Sellers often get these wrong.
