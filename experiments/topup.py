"""Finish the searches that hit their time limit before their trial budget.

* XGBoost: re-time CPU vs GPU on its *tuned* (large) configuration, then resume
  the study on the faster device.
* CatBoost: resume with a wider ``iterations`` range (its best trials sat at the
  upper bound; see ``config.json``).

Runs once, automatically, before the final comparison.
"""
from __future__ import annotations

import pandas as pd

from experiments import stage_b
from experiments.common import (RESULTS, GpuMonitor, config, log, read_json, run_fold,
                                write_json)


def retime_xgboost() -> None:
    """GPU vs CPU on the best XGBoost configuration; keep the faster accurate one."""
    var = read_json("best_variants.json")["xgboost"]["variant"]
    params = read_json("best_params.json")["xgboost"]["params"]
    seed = config()["selection_seed"]
    rows = []
    for device, threads in (("gpu", 14), ("cpu", 20), ("cpu", 14)):
        with GpuMonitor() as mon:
            r = run_fold("xgboost", params, var, seed, 0, device, threads)
        rows.append({"algorithm": "xgboost (tuned)", "device": device, "threads": threads,
                     "fit_s": r["fit_s"], "predict_s": r["predict_s"], "r2": r["r2"],
                     "rmse": r["rmse"], **mon.summary()})
        log.info("HW tuned %s", rows[-1])
    pd.DataFrame(rows).to_csv(RESULTS / "hardware_benchmark_tuned.csv", index=False)
    ok = [x for x in rows if x["r2"] >= max(y["r2"] for y in rows) - 0.003]
    win = min(ok, key=lambda x: x["fit_s"])
    choice = read_json("hardware_choice.json")
    choice["xgboost"] = {"device": win["device"], "threads": win["threads"]}
    write_json("hardware_choice.json", choice)
    log.info("HW tuned choice xgboost -> %s", choice["xgboost"])


def run() -> None:
    """Execute the top-up once (guarded by a marker file)."""
    if read_json("topup_done.json"):
        return
    retime_xgboost()
    stage_b.main(["xgboost", "catboost"])
    for algo in ("xgboost", "catboost"):  # force re-confirmation with the new parameters
        (RESULTS / f"confirm_{algo}.json").unlink(missing_ok=True)
    write_json("topup_done.json", {"done": True})


if __name__ == "__main__":
    run()
