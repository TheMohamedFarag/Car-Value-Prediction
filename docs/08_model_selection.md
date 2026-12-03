# Model selection and final model

Full benchmark code and results: `experiments/`. Production: `src/main/`.

## Comparison (tuned, fresh 5-fold CV on training data)

| Algorithm | R² | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.8576 ± 0.0064 | $2,656 | $5,320 |
| LightGBM | 0.8544 ± 0.0055 | $2,678 | $5,379 |
| CatBoost | 0.8483 ± 0.0048 | $2,711 | $5,491 |
| HistGradientBoosting (extra) | 0.8420 ± 0.0063 | $2,778 | $5,604 |
| Random Forest | 0.8223 ± 0.0049 | $2,960 | $5,944 |
| Ridge | 0.7351 ± 0.0044 | $3,886 | $7,257 |
| Linear Regression | 0.7349 ± 0.0041 | $3,887 | $7,259 |
| Lasso | 0.7349 ± 0.0042 | $3,886 | $7,260 |

## Selected: XGBoost

2 models are within 0.005 R2 of the best (xgboost, lightgbm). xgboost is selected on a weighted rank (accuracy counted three times): better on RMSE, MAE, train-validation gap, 1-car latency, 1000-car latency; worse on fold-to-fold stability, model size, training time.

## Final results

| Metric | Training | Cross-validation | Test |
|---|---|---|---|
| R² | 0.9526 | 0.8575 | 0.8682 |
| MAE | $1,944 | $2,654 | $2,598 |
| RMSE | $3,070 | $5,322 | $5,116 |

## Limits

- Price outliers were filtered on the whole dataset before the split, so test scores are optimistic.
- Cheap cars are over-priced and cars above $60k under-priced.
- Tree models show a train-to-validation R² gap of about 0.11.
