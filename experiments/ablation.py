"""Ablation of the winner: tuned XGBoost with and without target encoding (CV only)."""
from __future__ import annotations

from experiments.common import (config, cross_validate, hardware_choice, log, read_json,
                                write_json)


def main() -> None:
    """Score both encodings on the selection and confirmation folds."""
    params = read_json("best_params.json")["xgboost"]["params"]
    device, threads = hardware_choice("xgboost")
    out = []
    for te in (True, False):
        var = {"target": "raw", "encoder": {"encoding": "native", "target_encode": te}}
        for seed in (config()["selection_seed"], config()["confirmation_seed"]):
            r = cross_validate("xgboost", params, var, seed, device, threads, train_scores=True)
            out.append({"target_encode": te, "seed": seed, **r})
            log.info("ABL te=%s seed=%d R2=%.4f MAE=%.0f RMSE=%.0f", te, seed, r["r2_mean"],
                     r["mae_mean"], r["rmse_mean"])
    write_json("ablation_xgboost.json", out)


if __name__ == "__main__":
    main()
