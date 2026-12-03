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
| R² | 0.953 | 0.858 ± 0.007 | 0.868 |
| MAE | $1,944 | $2,654 | $2,598 |
| RMSE | $3,070 | $5,322 | $5,116 |

95% bootstrap range of test R²: 0.844 to 0.887. Median absolute error: $1,570.

## Errors by price

| Actual price | Test cars | MAE | Bias (predicted − actual) | Median % error |
|---|---|---|---|---|
| $0–5k | 6,080 | $1,781 | +$1,494 | 33% |
| $5–10k | 9,151 | $1,718 | +$577 | 16% |
| $10–20k | 10,286 | $2,326 | +$16 | 12% |
| $20–35k | 5,219 | $3,428 | −$805 | 10% |
| $35–60k | 1,592 | $6,004 | −$3,087 | 10% |
| $60k+ | 416 | $17,142 | −$10,592 | 12% |

## Findings

1. **Middle of the market is best.** Between $10k and $20k there is almost no bias.
2. **Pulled toward the middle.** Cheap cars are priced too high and expensive
   cars too low. Both ends have fewer or noisier listings.
3. **Newer cars are easier.** Median error is about 9% for 2020 and newer, and
   about 34% for cars older than 1995.
4. **What the model relies on most:** the typical price of the make and model,
   the year and age, the base model name and the fuel type.
5. **Some overfitting.** Training R² (0.953) is well above validation (0.858).
6. **Mileage is not strictly monotonic** at the low end: a sample 2015 Camry was
   priced lower at 10k miles than at 60k miles.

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
- Add constraints so that price cannot rise with mileage.
