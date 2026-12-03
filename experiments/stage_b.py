"""Stage B: hyperparameter optimisation of each algorithm's best preprocessing.

* linear models: exhaustive grid over ``alpha``
* tree models: Optuna TPE with a median pruner (bad configs stop after 2 folds),
  seeded with the default configuration and bounded by a per-study timeout.

Resumable: Optuna studies are stored in ``results/optuna.db``.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed

from experiments.common import (RESULTS, config, cross_validate, hardware_choice, log,
                                read_json, run_fold, summarize, write_json)

optuna.logging.set_verbosity(optuna.logging.WARNING)
STORAGE = f"sqlite:///{(RESULTS / 'optuna.db').as_posix()}"
GRID_CSV = RESULTS / "stage_b_linear_grid.csv"


def grid_linear(algo: str, var: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Grid search alpha for ridge / lasso (plain linear regression has nothing to tune)."""
    tune = cfg["tuning"].get(algo)
    if algo == "linear":
        alphas: list[float | None] = [None]
    elif algo == "ridge":
        alphas = tune["grid_alpha"]
    else:
        alphas = tune["grid_alpha_log" if var["target"] == "log" else "grid_alpha_raw"]
    rows = pd.read_csv(GRID_CSV).to_dict("records") if GRID_CSV.exists() else []
    done = {(r["algorithm"], str(r["alpha"])) for r in rows}
    for a in alphas:
        if (algo, str(a if a is not None else np.nan)) in done:
            continue
        params = {} if a is None else {"alpha": a}
        res = summarize(Parallel(n_jobs=5)(
            delayed(run_fold)(algo, params, var, cfg["selection_seed"], i, "cpu", 1, True)
            for i in range(cfg["n_folds"])))
        rows.append({"algorithm": algo, "alpha": a if a is not None else np.nan, **res})
        log.info("B %-6s alpha=%s R2=%.4f RMSE=%.0f", algo, a, res["r2_mean"], res["rmse_mean"])
        pd.DataFrame(rows).to_csv(GRID_CSV, index=False)


def suggest(trial: optuna.Trial, space: dict[str, list]) -> dict[str, Any]:
    """Draw one configuration from the JSON search space."""
    out: dict[str, Any] = {}
    for name, (kind, lo, hi) in space.items():
        log_scale = kind.endswith("_log")
        if kind.startswith("int"):
            out[name] = trial.suggest_int(name, lo, hi, log=log_scale)
        else:
            out[name] = trial.suggest_float(name, lo, hi, log=log_scale)
    return out


def optimise(algo: str, var: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Run / resume the Optuna study for one algorithm (minimises mean CV RMSE)."""
    tune = cfg["tuning"][algo]
    device, threads = hardware_choice(algo)
    study = optuna.create_study(
        study_name=algo, storage=STORAGE, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    if not study.trials:  # start from the Stage-A defaults, so tuning cannot do worse
        space = tune["space"]
        study.enqueue_trial({k: v for k, v in cfg["defaults"][algo].items() if k in space})

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, tune["space"])

        def on_fold(i: int, rows: list) -> None:
            trial.report(float(np.mean([r["rmse"] for r in rows])), i)
            if i < cfg["n_folds"] - 1 and trial.should_prune():
                raise optuna.TrialPruned()

        res = cross_validate(algo, params, var, cfg["selection_seed"], device, threads,
                             on_fold=on_fold)
        for k in ("r2_mean", "r2_std", "mae_mean", "rmse_mean", "rmse_std", "fit_s_mean"):
            trial.set_user_attr(k, res[k])
        log.info("B %-13s trial %3d R2=%.4f RMSE=%.0f fit=%.1fs", algo, trial.number,
                 res["r2_mean"], res["rmse_mean"], res["fit_s_mean"])
        return res["rmse_mean"]

    finished = [t for t in study.trials if t.state.is_finished()]
    remaining = tune["trials"] - len(finished)
    if remaining > 0:
        log.info("B %s: %d trials on %s (%d threads), timeout %ds", algo, remaining, device,
                 threads, tune["timeout_s"])
        study.optimize(objective, n_trials=remaining, timeout=tune["timeout_s"],
                       catch=(Exception,))
    states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
    log.info("B %s finished: %s best RMSE=%.0f", algo, states, study.best_value)
    study.trials_dataframe().to_csv(RESULTS / f"optuna_trials_{algo}.csv", index=False)


def main(algos: list[str]) -> None:
    """Tune every algorithm and write ``best_params.json``."""
    cfg = config()
    best_var = read_json("best_variants.json")
    for algo in algos:
        var = best_var[algo]["variant"]
        if algo in ("linear", "ridge", "lasso"):
            grid_linear(algo, var, cfg)
        else:
            optimise(algo, var, cfg)
        out = read_json("best_params.json", {})
        if algo in ("linear", "ridge", "lasso"):
            g = pd.read_csv(GRID_CSV)
            g = g[g["algorithm"] == algo].sort_values("rmse_mean").iloc[0]
            params = {} if pd.isna(g["alpha"]) else {"alpha": float(g["alpha"])}
            out[algo] = {"params": params, "search_rmse": float(g["rmse_mean"]),
                         "search_r2": float(g["r2_mean"])}
        else:
            study = optuna.load_study(study_name=algo, storage=STORAGE)
            t = study.best_trial
            counts = pd.Series([x.state.name for x in study.trials]).value_counts().to_dict()
            out[algo] = {"params": t.params, "search_rmse": t.value,
                         "search_r2": t.user_attrs["r2_mean"], "trials": counts}
        write_json("best_params.json", out)


if __name__ == "__main__":
    # fast, cheap studies first so partial results exist early
    main(sys.argv[1:] or ["linear", "ridge", "lasso", "hist_gbm", "lightgbm", "xgboost",
                          "catboost", "random_forest"])
