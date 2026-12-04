# Dashboard: what everything means, and likely questions

Start the site with `.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py`.
Switch dark/light with **System / Light / Dark** in the top-right **⋮** menu.

## Numbers to remember

| | Value |
|---|---|
| Listings used to train / test | 130,974 / 32,744 |
| Test R² / MAE / RMSE | 0.862 / $2,659 / $5,235 |
| Cross-validation R² (5 folds) | 0.852 |
| Training R² | 0.938 |
| Median absolute error | $1,586 |
| Algorithm | XGBoost, chosen from 8 (benchmark CV R² 0.858) |
| Price rule | More miles never raise the price |
| Verdict band | ±10% of the estimate |
| Likely range | 0.67 to 1.34 times the estimate |

## The 30-second pitch

"The model learned from about 131,000 US used-car listings. You describe a car,
it estimates the fair listing price and a likely range, and if you give the
asking price it says Good Deal, Fair Price or Overpriced."

## Market insights page

| On screen | What it is | If asked |
|---|---|---|
| Listings analysed | Rows in the training split | "Test rows are kept aside, so they are not counted." |
| Median price / mileage / year | Middle value, not average | "The median is not distorted by a few very expensive cars." |
| How listings are priced | Count per price band | "Most used cars are listed under $20,000, so the model has the most data there." |
| Mileage lowers value | Median price per mileage band | "These are raw listings, not model output." |
| Price by model year | Median price per year | **Why are 1990s cars above 2000s cars?** "The old ones still for sale are often kept as classics." |
| Median price by make / body type | 15 most listed makes; all body types | **Why both Truck and Pickup?** "Sellers chose those labels; we kept them as listed." |
| Condition matters | Median price by the seller's stated condition | **Why is Salvage above Fair?** "Salvage cars are often newer cars that were damaged; Fair cars are usually old." **Where is 'unknown'?** "38% of listings state no condition; they are left out of this chart." |

Code: `app_pages/market_insights.py`; data built by
`build_market_summary` in `src/main/evaluation.py`.

## Model performance page

| On screen | Meaning | If asked |
|---|---|---|
| Test R² 0.862 | Share of price variation explained on unseen cars | "1.0 is perfect, 0 is guessing the average." |
| MAE $2,659 | Average size of the error | "Typical miss, counting every error equally." |
| RMSE $5,235 | Error with big misses weighted more | **Why so much bigger than MAE?** "A few expensive or odd cars miss by a lot." |
| Median absolute error $1,586 | Half of cars are within this | "More representative than the average." |
| Training vs test | 0.938 vs 0.862 | **Is it overfitting?** "Somewhat. The honest figures are cross-validation and test, and those two agree." |
| Test above cross-validation | 0.862 vs 0.852 | "Each cross-validation fold trains on less data (80% of the training set)." |
| Blue price-rule box | Monotonic constraint on mileage | See "The price rule" below. |
| Eight models compared | 5-fold CV of each, no price rule | **Why XGBoost 0.858 here but 0.852 above?** "The final model adds the mileage rule, which costs a little accuracy." |
| Why XGBoost, not LightGBM? | Within 0.005 R² of each other | "XGBoost was ahead on RMSE, MAE, overfitting gap and speed." |
| Why not Random Forest? | 0.822 and 608 MB | "Less accurate and far larger." |
| Typical error (%) chart | Median % error by true price | **Why 34% for cheap cars?** "$1,000 on a $3,000 car is a big percentage." |
| Over/under chart | Average estimate minus price | "Models pull toward the middle: cheap cars come out high, expensive low." |
| What the model relies on | XGBoost gain, grouped | "It shows what the model uses, not what causes prices." |
| Robustness checks | 11 input stress tests | **Why does 'Typical cars' show R² 0.814?** "It is a random sample of 2,000 test cars; the 0.862 is all 32,744." |

Code: `app_pages/model_performance.py`, `src/main/evaluation.py`,
`src/main/robustness.py`.

## Price check page

### The lists

| Question | Answer |
|---|---|
| **Why can't I choose front-wheel drive for an F-150?** | The lists show only what was built, from US EPA data for that model and year. |
| **Why did my choice change by itself?** | A change higher up made it impossible; the blue box says what changed. |
| **Why 4WD / AWD together?** | The listings use one value, "4wd", for both. |
| **Why "Camry" and "Camry LE" separately?** | Sellers wrote trims in the model field, and the model learned them that way. |
| **What do "Not sure" and "Other" do?** | They tell the model nothing specific about that detail; it relies on the rest. |
| **My car is not in the list.** | Choose "Other (type the name)". |
| **Why is "Check price" greyed out?** | The details cannot describe one real car; the red box says why. |
| **Why does the year slider stop there?** | Those are the years the model is listed for and was built. |

### The results

The result panel shows the estimate, a verdict badge and a price bar. The bar is green
up to 90% of the estimate (Good Deal), blue in between (Fair Price) and amber from 110%
(Overpriced). The white pin is the asking price (or the estimate if none was given), the
dark line is the estimate, and the bracket underneath is the likely range. **Why is the
likely range wider than the Fair Price band?** The band is the rule for judging an asking
price; the range shows how much real listings vary around the estimate. An asking price
far off the scale sits at the end of the bar.

| On screen | Meaning |
|---|---|
| Fair price estimate | The model's estimate of the **listing** price. |
| Likely low / high | In testing, about 80% of cars were listed between 0.67 and 1.34 times the estimate (10th and 90th percentiles of actual ÷ predicted, from cross-validation). |
| Good Deal | Asking price at least 10% below the estimate. |
| Fair Price | Within 10%. |
| Overpriced | At least 10% above. |

Example: 2015 Toyota Camry, 116,144 miles, good, clean title gives **$11,391**
(range $7,682 to $15,273). Asking $18,000 is Overpriced by $6,609.

### Questions about odd-looking prices

| Question | Answer |
|---|---|
| **Does more mileage ever raise the price?** | No. The model has a rule that forbids it. |
| **Why is 0 miles priced like 11 miles?** | Sellers type 0 or 1 when they do not give the mileage, so the model treats 10 or less as a placeholder. A typed value that low is priced as 11 miles, and a note says so. |
| **Can the price stay the same when mileage changes?** | Yes. The model works in steps, so small changes can have no effect. |
| **A newer year is cheaper!** | Happens in 54 of 1,275 year steps tested (4%), usually by about 2%. The largest: 2002 heavy diesel trucks above 2003, because buyers prefer the older 7.3L engine replaced during 2003. |
| **"New" is cheaper than "Like new"!** | Happens in some cars: sellers use "new" loosely for used cars, so the label is noisy. |
| **Why no year rule too?** | We tried it: test R² fell to 0.852 and cross-validation to about 0.84, below our 0.85 goal. |
| **Why is a very cheap estimate so uncertain?** | Cars under about $5,000 have the largest percentage error. |
| **Why a note about low mileage?** | Few older cars have very low mileage, so there is little to learn from. |

Reproduce the figures: `python experiments/probe_prices.py`.

### The price rule

Without it, some estimates rose with mileage (a 2015 Ford Explorer: $7,334 at
10,000 miles but $13,977 at 30,000). The cause was the data: very few
low-mileage listings, and 22% of 2013-2017 listings under 15,000 miles were
priced below $8,000 (down-payment adverts, typing mistakes). The rule is a
monotonic constraint in XGBoost on all four mileage features. Cost: test R²
0.868 to 0.862, MAE $2,598 to $2,659.

### The CSV tab

- Needs `make` and `model`; other columns are optional.
- `consistency` says "ok" or what does not fit. Rows are scored, not removed.
- **Input notes** list anything that was filled in or corrected.
- Limits: 5 MB and 5,000 cars.
- Text that a spreadsheet would run as a formula gets a leading apostrophe in the
  download.

## Security questions

| Question | Answer |
|---|---|
| Who can open the site? | Only this computer (`address = "localhost"`). Docker publishes the ports on purpose. |
| What if a bad file is uploaded? | A plain message is shown; details go to `logs.log`. Size and row limits apply. |
| Can uploaded text run code? | No. Text is shown literally, and downloads are made formula-safe. |
| Do errors reveal file paths? | No: tracebacks are hidden (`showErrorDetails = "none"`). |
| Is there a login? | No. It is a local demo; a public deployment would need one, plus HTTPS. |
| Were the libraries scanned for vulnerabilities? | No automated scan was run. Versions are pinned and consistent (`uv pip check`). |

## Honest limits

- Prices are asking prices, not sale prices.
- US listings only; one snapshot in time. No inflation or market updates.
- Price outliers were removed before the train/test split, so unusual cars are
  harder than the test score suggests.
- Condition, title and body type are whatever sellers typed.
- The estimate does not see photos, accidents, service history or options.
