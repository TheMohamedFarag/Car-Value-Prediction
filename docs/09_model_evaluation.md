# Stage 9: Model Evaluation and Error Analysis

Notebook: `notebooks/09_model_evaluation.ipynb`. Code: `src/main/evaluation.py`
and `src/main/robustness.py`. Run with `python run.py evaluate` and
`python run.py robustness`.

## Method

- The final XGBoost pipeline is scored once on 32,744 held-out test rows.
- Metrics: R², MAE, RMSE, plus median absolute error.
- Stability: 5-fold cross-validation on the training rows, and 200 bootstrap
  resamples of the test set.
- Errors are broken down by price band, model year and make.

## Results

| Metric | Training | Cross-validation | Test |
|---|---|---|---|
| R² | 0.938 | 0.852 ± 0.007 | 0.862 |
| MAE | $2,131 | $2,711 | $2,659 |
| RMSE | $3,521 | $5,420 | $5,235 |

95% bootstrap range of test R²: 0.838 to 0.881. Median absolute error: $1,586.

## Errors by price

| Actual price | Test cars | MAE | Bias (predicted − actual) | Median % error |
|---|---|---|---|---|
| $0–5k | 6,080 | $1,840 | +$1,412 | 34% |
| $5–10k | 9,151 | $1,779 | +$593 | 16% |
| $10–20k | 10,286 | $2,362 | −$2 | 12% |
| $20–35k | 5,219 | $3,517 | −$805 | 10% |
| $35–60k | 1,592 | $6,183 | −$3,004 | 10% |
| $60k+ | 416 | $17,027 | −$9,216 | 12% |

## Findings

1. **Middle of the market is best.** Between $10k and $20k there is almost no bias.
2. **Pulled toward the middle.** Cheap cars are priced too high and expensive
   cars too low. Both ends have fewer or noisier listings.
3. **Newer cars are easier.** Median error is about 9% for 2020 and newer, and
   about 37% for cars older than 1995.
4. **What the model relies on most:** the model name, mileage, model year and
   age, then make and fuel type.
5. **Some overfitting.** Training R² (0.938) is above validation (0.852).
6. **Price never rises with mileage.** Without a rule, cheap low-mileage adverts
   made some estimates rise with mileage (a 2015 Explorer: $7,334 at 10k miles,
   $13,977 at 30k). A monotonic constraint on every mileage feature fixed this.
7. **Two oddities remain, and come from the listings.** "New" can price a little
   below "like new" (sellers use "new" loosely), and 2002 heavy-duty diesel trucks
   price above 2003 ones (buyers prefer the older 7.3L engine, replaced in 2003).

## Limits

- `data_cleaning.py` removed price outliers using the whole dataset before the
  split. Test scores are therefore optimistic for unusual or mispriced listings.
- Scores are not comparable with the earlier results on the old cleaning.
- Prices are listing prices, not confirmed sale prices.

## Robustness

All 11 scenarios pass: standard rows, extreme specifications, unseen categories,
missing values, malformed types, missing columns, empty input, batch against
single predictions, row order, repeatability and a mileage trend check.

## Possible next steps

- Split the data before outlier filtering, to measure performance on raw listings.
- Predict a price range directly (quantile models) for expensive cars.
