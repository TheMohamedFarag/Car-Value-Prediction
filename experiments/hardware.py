"""Inspect the machine and benchmark CPU vs GPU / thread counts per algorithm.

Writes ``hardware_info.json``, ``hardware_benchmark.csv`` and
``hardware_choice.json`` (used by the tuning stage).
"""
from __future__ import annotations

import json
import platform
import subprocess
from typing import Any

import pandas as pd
import psutil

from experiments.common import (RESULTS, GpuMonitor, config, log, read_json, run_fold,
                                write_json)

THREADS = (8, 14, 20)


def machine_info() -> dict[str, Any]:
    """CPU, RAM, GPU, CUDA and library versions."""
    import catboost
    import lightgbm
    import numpy
    import pandas
    import sklearn
    import xgboost
    from catboost.utils import get_gpu_device_count

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    banner = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = next((ln.split("CUDA Version:")[1].split("|")[0].strip()
                 for ln in banner.splitlines() if "CUDA Version:" in ln), "not reported")
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip()
    build = xgboost.build_info()
    try:
        import cuml  # noqa: F401

        cuml_ok = True
    except Exception:
        cuml_ok = False
    try:
        lightgbm.LGBMRegressor(device_type="gpu", n_estimators=2, verbose=-1).fit(
            [[0.0], [1.0]] * 50, [0.0, 1.0] * 50)
        lgbm_gpu = True
    except Exception:
        lgbm_gpu = False
    return {"cpu": cpu, "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "gpu": smi, "driver_cuda_version": cuda, "python": platform.python_version(),
            "os": platform.platform(),
            "xgboost_built_with_cuda": bool(build.get("USE_CUDA")),
            "xgboost_cuda_version": ".".join(map(str, build.get("CUDA_VERSION", []))),
            "catboost_gpu_devices": get_gpu_device_count(), "lightgbm_gpu_build": lgbm_gpu,
            "cuml_available": cuml_ok,
            "versions": {m.__name__: m.__version__ for m in
                         (numpy, pandas, sklearn, xgboost, lightgbm, catboost)}}


def main() -> None:
    """Benchmark fold 0 of each tree algorithm's best Stage-A variant."""
    info = machine_info()
    write_json("hardware_info.json", info)
    log.info("machine: %s", json.dumps(info))
    cfg = config()
    best = read_json("best_variants.json")
    seed = cfg["selection_seed"]
    rows, choice = [], {}
    for algo in ("xgboost", "catboost", "lightgbm", "random_forest", "hist_gbm"):
        var, params = best[algo]["variant"], cfg["defaults"][algo]
        options = [("cpu", t) for t in THREADS]
        if algo in ("xgboost", "catboost"):
            options = [("gpu", 14)] + options
        run_fold(algo, params, var, seed, 0, options[0][0], options[0][1])  # warm-up / caching
        for device, threads in options:
            with GpuMonitor() as mon:
                r = run_fold(algo, params, var, seed, 0, device, threads)
            row = {"algorithm": algo, "device": device, "threads": threads, "fit_s": r["fit_s"],
                   "predict_s": r["predict_s"], "r2": r["r2"], "rmse": r["rmse"], **mon.summary()}
            rows.append(row)
            log.info("HW %s", row)
            pd.DataFrame(rows).to_csv(RESULTS / "hardware_benchmark.csv", index=False)
        mine = [x for x in rows if x["algorithm"] == algo]
        top = max(x["r2"] for x in mine)
        ok = [x for x in mine if x["r2"] >= top - 0.003]  # never trade accuracy for speed
        win = min(ok, key=lambda x: x["fit_s"])
        choice[algo] = {"device": win["device"], "threads": win["threads"]}
        log.info("HW CHOICE %s -> %s", algo, choice[algo])
        write_json("hardware_choice.json", choice)


if __name__ == "__main__":
    main()
