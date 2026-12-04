"""Honest comparison of the tuned algorithms and selection of ONE winner.

Each tuned configuration is re-evaluated with 5-fold CV using a *different* seed
from the one used for tuning (so the numbers are not inflated by the search),
recording train scores, stability, fit time, prediction latency and model size.
Out-of-fold predictions are also used to test whether a two-model average is
worth the extra complexity. The test set is NOT touched here.
"""
from __future__ import annotations

import itertools
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from experiments.common import (CACHE, RESULTS, config, encoded, folds, hardware_choice, log,
                                make_model, metrics, read_json, run_fold, summarize,
                                to_dollars, variant_key, write_json)
from src.main.features import CarFeatureBuilder, FeatureEncoder
from src.utils.io import load_split

ENSEMBLE_MIN_GAIN = 0.02  # an average must cut RMSE by >= 2% to justify two models
TIE_R2 = 0.005


def latency(model: Any, algo: str, var: dict[str, Any], builder: Any, encoder: Any,
            raw: pd.DataFrame, log_range: tuple[float, float]) -> dict[str, float]:
    """Median end-to-end CPU latency (features + encoding + model) for 1 and 1000 rows."""
    if algo == "xgboost":
        model.set_params(device="cpu")
    out = {}
    for n, reps in ((1, 15), (1000, 5)):
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            to_dollars(model.predict(encoder.transform(builder.transform(raw.iloc[:n]))),
                       var["target"], log_range)
            times.append(time.perf_counter() - t)
        out[f"latency_{n}_ms"] = float(np.median(times) * 1000)
    return out


def evaluate(algo: str, var: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Confirmation CV of one algorithm; also latency and size from fold 0."""
    cfg = config()
    seed = cfg["confirmation_seed"]
    device, threads = hardware_choice(algo)
    if algo in ("linear", "ridge", "lasso"):
        device, threads = "cpu", 14
    y_all = load_split()["y_train"].to_numpy(float)
    oof = np.zeros(len(y_all))
    rows, extra = [], {}
    for i in range(cfg["n_folds"]):
        r = run_fold(algo, params, var, seed, i, device, threads, train_scores=True, keep=True)
        oof[r["valid_idx"]] = r["pred"]
        if i == 0:
            data = load_split()
            from sklearn.model_selection import KFold

            tr, _ = next(iter(KFold(cfg["n_folds"], shuffle=True, random_state=seed)
                              .split(data["X_train"])))
            f = folds(seed)[0]
            builder = CarFeatureBuilder().fit(data["X_train"].iloc[tr])
            y_t = np.log1p(f["y_train"]) if var["target"] == "log" else f["y_train"]
            encoder = FeatureEncoder(**var["encoder"])
            encoder.fit_transform(f["train"], y_t)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "m.pkl"
                joblib.dump((builder, encoder, r["model"]), p, compress=3)
                extra["model_size_mb"] = p.stat().st_size / 1e6
                t = time.perf_counter()
                joblib.load(p)
                extra["load_s"] = time.perf_counter() - t
            raw = data["X_train"].iloc[:1000]
            extra.update(latency(r["model"], algo, var, builder, encoder, raw, r["log_range"]))
        r.pop("model")
        rows.append({k: v for k, v in r.items() if k not in ("pred", "valid_idx", "log_range")})
        log.info("C %-13s fold %d R2=%.4f", algo, i, r["r2"])
    s = summarize(rows)
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / f"oof_{algo}.npy", oof)
    oof_m = metrics(y_all, oof)
    return {"algorithm": algo, "device": device, "threads": threads, "variant": var,
            "params": params, **s, **{f"oof_{k}": v for k, v in oof_m.items()},
            "r2_gap": s["train_r2_mean"] - s["r2_mean"], **extra}


def ensemble_check(table: pd.DataFrame) -> dict[str, Any]:
    """Would averaging two of the top three models beat the best single model by enough?"""
    y = load_split()["y_train"].to_numpy(float)
    top = table.head(3)["algorithm"].tolist()
    best_rmse = float(table.iloc[0]["oof_rmse"])
    results = []
    for a, b in itertools.combinations(top, 2):
        pa, pb = np.load(CACHE / f"oof_{a}.npy"), np.load(CACHE / f"oof_{b}.npy")
        m = metrics(y, (pa + pb) / 2)
        results.append({"members": [a, b], **m, "rmse_gain_pct": 100 * (1 - m["rmse"] / best_rmse)})
    top_res = max(results, key=lambda r: r["rmse_gain_pct"])
    return {"best_single_rmse": best_rmse, "pairs": results,
            "adopt": bool(top_res["rmse_gain_pct"] >= 100 * ENSEMBLE_MIN_GAIN), "best_pair": top_res}


def select(table: pd.DataFrame) -> tuple[str, str]:
    """Highest confirmation CV R2; within ``TIE_R2`` prefer the faster / smaller model."""
    ranked = table.sort_values("r2_mean", ascending=False).reset_index(drop=True)
    leader = ranked.iloc[0]
    close = ranked[ranked["r2_mean"] >= leader["r2_mean"] - TIE_R2].copy()
    if len(close) == 1:
        return str(leader["algorithm"]), (
            f"{leader['algorithm']} has the highest confirmation CV R2 ({leader['r2_mean']:.4f}); "
            f"no other model is within {TIE_R2}.")
    # inside a statistical tie: weigh RMSE, MAE, gap, stability, latency and size by rank
    score = sum(close[c].rank(method="min") * w for c, w in
                (("rmse_mean", 3), ("mae_mean", 3), ("r2_std", 1), ("r2_gap", 1),
                 ("latency_1_ms", 1), ("latency_1000_ms", 1), ("model_size_mb", 1)))
    win = close.loc[score.idxmin()]
    # state truthfully which criteria the winner leads on and which it does not
    checks = {"RMSE": "rmse_mean", "MAE": "mae_mean", "fold-to-fold stability": "r2_std",
              "train-validation gap": "r2_gap", "1-car latency": "latency_1_ms",
              "1000-car latency": "latency_1000_ms", "model size": "model_size_mb",
              "training time": "fit_s_mean"}
    leads = [n for n, c in checks.items() if win[c] <= close[c].min()]
    trails = [n for n, c in checks.items() if win[c] > close[c].min()]
    return str(win["algorithm"]), (
        f"{len(close)} models are within {TIE_R2} R2 of the best "
        f"({', '.join(close['algorithm'])}). {win['algorithm']} is selected on a weighted rank "
        f"(accuracy counted three times): better on {', '.join(leads)}; "
        f"worse on {', '.join(trails) or 'nothing'}.")


def main() -> None:
    """Evaluate every tuned algorithm, write the comparison and pick the winner."""
    from experiments.topup import run as top_up

    top_up()
    best_var = read_json("best_variants.json")
    best_par = read_json("best_params.json")
    done = {}
    for algo in config()["algorithms"]:
        cache_name = f"confirm_{algo}.json"
        res = read_json(cache_name)
        if res is None:
            res = evaluate(algo, best_var[algo]["variant"], best_par[algo]["params"])
            write_json(cache_name, res)
        done[algo] = res
    table = (pd.DataFrame(done.values()).sort_values("r2_mean", ascending=False)
             .reset_index(drop=True))
    table.to_csv(RESULTS / "comparison.csv", index=False)
    winner, reason = select(table)
    ens = ensemble_check(table)
    log.info("SELECTED %s -> %s | ensemble adopt=%s gain=%.2f%%", winner, reason, ens["adopt"],
             ens["best_pair"]["rmse_gain_pct"])
    write_json("selection.json", {"winner": winner, "reason": reason, "ensemble": ens,
                                  "winner_config": done[winner]})
    print(table[["algorithm", "r2_mean", "r2_std", "mae_mean", "rmse_mean", "train_r2_mean",
                 "r2_gap", "fit_s_mean", "latency_1_ms", "latency_1000_ms",
                 "model_size_mb"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
