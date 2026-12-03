"""Stage A: find the best preprocessing for every algorithm (default settings, 5-fold CV).

Resumable: finished (algorithm, variant) pairs in ``stage_a.csv`` are skipped.
"""
from __future__ import annotations

import itertools
from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from experiments.common import (RESULTS, config, cross_validate, folds, hardware_choice, log,
                                run_fold, summarize, variant_name, write_json)

CSV = RESULTS / "stage_a.csv"


def v(encoding: str, target: str, **enc: Any) -> dict[str, Any]:
    """Shorthand for a preprocessing variant."""
    return {"target": target, "encoder": {"encoding": encoding, **enc}}


def variants(algo: str) -> list[dict[str, Any]]:
    """Preprocessing options tested for each algorithm."""
    targets = ("raw", "log")
    if algo in ("linear", "ridge", "lasso"):
        extras = ({}, {"use_agg": False}, {"interactions": True})
        return [v("onehot_scaled", t, target_encode=te, **ex)
                for t, te, ex in itertools.product(targets, (False, True), extras)]
    if algo == "random_forest":
        return [v(e, t, target_encode=te) for e, t, te in
                itertools.product(("onehot", "ordinal"), targets, (False, True))]
    if algo in ("xgboost", "lightgbm"):
        base = [v(e, t, target_encode=te) for e, t, te in
                itertools.product(("native", "ordinal"), targets, (False, True))]
        return base + [v("native", t, raw_model=True) for t in targets]
    if algo == "catboost":
        return [v("catboost", t, target_encode=te, raw_model=rm) for t, te, rm in
                itertools.product(targets, (False, True), (False, True))]
    if algo == "hist_gbm":
        return [v("ordinal", t, target_encode=te) for t, te in
                itertools.product(targets, (False, True))]
    raise ValueError(algo)


def main() -> None:
    """Run all variants and write ``stage_a.csv`` + ``best_variants.json``."""
    cfg = config()
    seed = cfg["selection_seed"]
    folds(seed)
    done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["algorithm", "variant"])
    rows = done.to_dict("records")
    seen = set(zip(done["algorithm"], done["variant"]))
    for algo in cfg["algorithms"]:
        device, threads = hardware_choice(algo)
        params = cfg["defaults"][algo]
        for var in variants(algo):
            name = variant_name(var)
            if (algo, name) in seen:
                continue
            try:
                if algo in ("linear", "ridge", "lasso"):  # cheap: folds in parallel
                    res = summarize(Parallel(n_jobs=5)(
                        delayed(run_fold)(algo, params, var, seed, i, "cpu", 1, True)
                        for i in range(cfg["n_folds"])))
                else:
                    res = cross_validate(algo, params, var, seed, device, threads, train_scores=True)
                rows.append({"algorithm": algo, "variant": name, "spec": str(var), **res})
                log.info("A %-13s %-34s R2=%.4f MAE=%.0f RMSE=%.0f fit=%.1fs", algo, name,
                         res["r2_mean"], res["mae_mean"], res["rmse_mean"], res["fit_s_mean"])
            except Exception as exc:  # record and keep going
                rows.append({"algorithm": algo, "variant": name, "spec": str(var),
                             "error": repr(exc)[:300]})
                log.error("A %s %s failed: %r", algo, name, exc)
            pd.DataFrame(rows).to_csv(CSV, index=False)

    import ast

    df = pd.DataFrame(rows).dropna(subset=["r2_mean"])
    best = {}
    for algo, grp in df.groupby("algorithm"):
        top = grp["r2_mean"].max()
        near = grp[grp["r2_mean"] >= top - 0.002].sort_values("mae_mean")  # tie -> lower MAE
        row = near.iloc[0]
        best[algo] = {"variant": ast.literal_eval(row["spec"]), "name": row["variant"],
                      "r2": row["r2_mean"], "mae": row["mae_mean"], "rmse": row["rmse_mean"]}
        log.info("BEST variant for %s: %s (R2=%.4f)", algo, row["variant"], row["r2_mean"])
    write_json("best_variants.json", best)


if __name__ == "__main__":
    main()
