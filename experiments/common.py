"""Shared experiment machinery (benchmarking only - never imported by production).

Feature building (Member 3's preprocessor) is fitted once per CV fold and cached,
and each preprocessing variant is encoded once per fold, so thousands of model
fits reuse the same arrays instead of repeating the preprocessing.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from src.conf.config import PROJECT_ROOT
from src.main.features import CarFeatureBuilder, FeatureEncoder, categorical_columns
from src.utils.io import load_split
from src.utils.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("experiments")

EXP_DIR = PROJECT_ROOT / "experiments"
RESULTS = EXP_DIR / "results"
CACHE = EXP_DIR / "cache"
PHYSICAL_CORES = 14
GPU_ALGOS = ("xgboost", "catboost")


def config() -> dict[str, Any]:
    """Experiment settings from ``experiments/config.json``."""
    return json.loads((EXP_DIR / "config.json").read_text())


def read_json(name: str, default: Any = None) -> Any:
    """Read ``experiments/results/<name>`` or return ``default``."""
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else default


def write_json(name: str, obj: Any) -> None:
    """Write ``experiments/results/<name>``."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=float))


def hardware_choice(algo: str) -> tuple[str, int]:
    """(device, threads) chosen by the hardware benchmark, with sensible defaults."""
    hw = read_json("hardware_choice.json", {})
    if algo in hw:
        return hw[algo]["device"], hw[algo]["threads"]
    return ("gpu" if algo in GPU_ALGOS else "cpu"), PHYSICAL_CORES


# ---------------------------------------------------------------- data / folds
@lru_cache(maxsize=2)
def folds(seed: int) -> list[dict[str, Any]]:
    """Per-fold engineered feature frames (builder fitted on the fold's train rows)."""
    path = CACHE / f"folds_{seed}.pkl"
    if path.exists():
        return joblib.load(path)
    data = load_split()
    X, y = data["X_train"], data["y_train"]
    out = []
    kf = KFold(n_splits=config()["n_folds"], shuffle=True, random_state=seed)
    for i, (tr, va) in enumerate(kf.split(X)):
        builder = CarFeatureBuilder().fit(X.iloc[tr])
        out.append({"train": builder.transform(X.iloc[tr]), "valid": builder.transform(X.iloc[va]),
                    "y_train": y.iloc[tr].to_numpy(float), "y_valid": y.iloc[va].to_numpy(float),
                    "valid_idx": va})
        log.info("features built: seed=%d fold=%d", seed, i + 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, path)
    return out


@lru_cache(maxsize=64)
def encoded(seed: int, fold: int, variant_key: str) -> tuple[Any, Any, np.ndarray, tuple[float, float]]:
    """Encoded (X_train, X_valid, y_train_transformed, log_range) for one variant and fold."""
    v = json.loads(variant_key)
    f = folds(seed)[fold]
    y_t = np.log1p(f["y_train"]) if v["target"] == "log" else f["y_train"]
    enc = FeatureEncoder(**v["encoder"])
    Xtr = enc.fit_transform(f["train"], y_t)
    return Xtr, enc.transform(f["valid"]), y_t, (float(y_t.min()), float(y_t.max()))


def variant_key(variant: dict[str, Any]) -> str:
    """Canonical string for a variant ``{"target": ..., "encoder": {...}}``."""
    return json.dumps(variant, sort_keys=True)


def variant_name(v: dict[str, Any]) -> str:
    """Short human label, e.g. ``native|log|te``."""
    e = v["encoder"]
    flags = [n for n, on in (("te", e.get("target_encode")), ("rawmodel", e.get("raw_model")),
                             ("noagg", not e.get("use_agg", True)),
                             ("interact", e.get("interactions"))) if on]
    return "|".join([e["encoding"], v["target"], *flags])


# ---------------------------------------------------------------- models
def make_model(algo: str, params: dict[str, Any], variant: dict[str, Any],
               device: str, threads: int) -> Any:
    """Instantiate one regressor on the requested device."""
    raw_model = variant["encoder"].get("raw_model", False)
    if algo == "linear":
        from sklearn.linear_model import LinearRegression

        return LinearRegression()
    if algo == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=params.get("alpha", 1.0), solver="sparse_cg", max_iter=2000, tol=1e-5)
    if algo == "lasso":
        from sklearn.linear_model import Lasso

        default = 1e-4 if variant["target"] == "log" else 1.0
        return Lasso(alpha=params.get("alpha", default), max_iter=3000, tol=1e-3,
                     selection="random", random_state=42)
    if algo == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(random_state=42, n_jobs=threads, **params)
    if algo == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(tree_method="hist", device="cuda" if device == "gpu" else "cpu",
                                enable_categorical=variant["encoder"]["encoding"] == "native",
                                random_state=42, n_jobs=threads, **params)
    if algo == "lightgbm":
        import lightgbm as lgbm

        return lgbm.LGBMRegressor(random_state=42, n_jobs=threads, verbose=-1,
                                  subsample_freq=1, **params)
    if algo == "catboost":
        from catboost import CatBoostRegressor

        extra = {"task_type": "GPU", "devices": "0"} if device == "gpu" else {}
        return CatBoostRegressor(cat_features=categorical_columns(raw_model), random_seed=42,
                                 verbose=0, thread_count=threads, max_ctr_complexity=1,
                                 border_count=254, allow_writing_files=False,
                                 **{**{"bootstrap_type": "Bayesian"}, **params}, **extra)
    if algo == "hist_gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(random_state=42, early_stopping=False, **params)
    raise ValueError(algo)


def to_dollars(pred: np.ndarray, target: str, log_range: tuple[float, float]) -> np.ndarray:
    """Invert the target transform exactly like ``TargetAwareRegressor`` (then clip at 0)."""
    pred = np.asarray(pred, float)
    if target == "log":
        pred = np.expm1(np.clip(pred, *log_range))
    return np.clip(pred, 0, None)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """R2, MAE, RMSE in dollars."""
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p)))}


def run_fold(algo: str, params: dict[str, Any], variant: dict[str, Any], seed: int, fold: int,
             device: str, threads: int, train_scores: bool = False,
             keep: bool = False) -> dict[str, Any]:
    """Fit on one fold and score the held-out rows."""
    from threadpoolctl import threadpool_limits

    key = variant_key(variant)
    Xtr, Xva, ytr_t, log_range = encoded(seed, fold, key)
    f = folds(seed)[fold]
    limit = 2 if algo in ("linear", "ridge", "lasso") else threads
    with threadpool_limits(limits=limit):
        model = make_model(algo, params, variant, device, threads)
        t0 = time.perf_counter()
        model.fit(Xtr, ytr_t)
        t1 = time.perf_counter()
        pred = to_dollars(model.predict(Xva), variant["target"], log_range)
        t2 = time.perf_counter()
        out = {**metrics(f["y_valid"], pred), "fit_s": t1 - t0, "predict_s": t2 - t1}
        if train_scores:
            ptr = to_dollars(model.predict(Xtr), variant["target"], log_range)
            out.update({f"train_{k}": v for k, v in metrics(f["y_train"], ptr).items()})
    if keep:
        out.update({"model": model, "pred": pred, "valid_idx": f["valid_idx"],
                    "log_range": log_range})
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean and std of every numeric fold metric."""
    df = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, float)} for r in rows])
    out = {}
    for c in df.columns:
        out[f"{c}_mean"] = float(df[c].mean())
        out[f"{c}_std"] = float(df[c].std(ddof=0))
    return out


def cross_validate(algo: str, params: dict[str, Any], variant: dict[str, Any], seed: int,
                   device: str, threads: int, train_scores: bool = False,
                   on_fold: Callable[[int, list], None] | None = None) -> dict[str, float]:
    """Sequential K-fold CV; ``on_fold`` may raise to prune."""
    rows = []
    for i in range(config()["n_folds"]):
        rows.append(run_fold(algo, params, variant, seed, i, device, threads, train_scores))
        if on_fold:
            on_fold(i, rows)
    return summarize(rows)


# ---------------------------------------------------------------- GPU monitor
class GpuMonitor:
    """Sample ``nvidia-smi`` while a block runs, to prove the GPU is actually used."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.util: list[int] = []
        self.mem: list[int] = []
        self._stop = threading.Event()

    def _sample(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True)
            try:
                u, m = out.stdout.strip().split(",")
                self.util.append(int(u))
                self.mem.append(int(m))
            except ValueError:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuMonitor":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def summary(self) -> dict[str, float]:
        """Peak / mean utilisation and peak memory (MiB)."""
        if not self.util:
            return {}
        return {"gpu_util_peak": max(self.util), "gpu_util_mean": float(np.mean(self.util)),
                "gpu_mem_peak_mib": max(self.mem), "gpu_mem_start_mib": self.mem[0]}
