# Model benchmarks (not part of production)

These scripts chose the project's single production model. Prediction and the
app never import anything from this folder.

## Rerun (several hours on the project laptop)

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-experiments.txt
```

Results are resumable: finished work in `results/` is skipped. To start from
scratch, move `results/` and `cache/` elsewhere first, and reset
`config.json` as needed.

```powershell
.venv\Scripts\python.exe -m experiments.stage_a
```

```powershell
.venv\Scripts\python.exe -m experiments.hardware
```

```powershell
.venv\Scripts\python.exe -m experiments.stage_b
```

```powershell
.venv\Scripts\python.exe -m experiments.confirm
```

| Script | Does | Writes |
|---|---|---|
| `stage_a.py` | every preprocessing variant per algorithm, 5-fold CV | `stage_a.csv`, `best_variants.json` |
| `hardware.py` | machine inspection, CPU vs GPU and thread timings | `hardware_*.json/csv` |
| `stage_b.py` | grid search (linear) and Optuna (trees) | `best_params.json`, `optuna.db`, trial CSVs |
| `topup.py` | finishes searches that hit their time limit (run by `confirm`) | `hardware_benchmark_tuned.csv` |
| `confirm.py` | re-scores tuned models on new folds, latency, size, ensemble test, selection | `comparison.csv`, `selection.json` |

The winner's settings are copied into `src/conf/design.json` -> `final_model`;
`python -m src.main.model` then trains it.
