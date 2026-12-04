"""Train and export THE project model (XGBoost). Production code - one algorithm only.

The algorithm, preprocessing and hyperparameters were chosen by the benchmarks in
``experiments/`` and are stored in ``src/conf/design.json`` -> ``final_model``.

Pipeline saved in ``best_model.pkl``::

    CarFeatureBuilder -> FeatureEncoder -> XGBRegressor -> price in dollars

Workflow-chart mapping: ``model.py`` + ``best_model.pkl``.
Run from the repo root:  ``python -m src.main.model``
"""
from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.conf.config import get_config, get_default, resolve_path
from src.main.evaluation import regression_metrics
from src.main.features import CarFeatureBuilder, FeatureEncoder
from src.utils.io import load_split, save_json
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_pipeline(config: dict[str, Any] | None = None,
                   overrides: dict[str, Any] | None = None) -> Pipeline:
    """Create the unfitted production pipeline from ``design.json``.

    Args:
        config: Optional pre-loaded config.
        overrides: Extra ``XGBRegressor`` parameters (used by tests for speed).

    Returns:
        ``Pipeline(builder, encoder, model)``.

    Raises:
        ValueError: If the config asks for anything but the selected algorithm / target.
    """
    cfg = config or get_config()
    final = cfg["final_model"]
    if final["algorithm"] != "xgboost" or final["target"] != "raw":
        raise ValueError("production supports the selected model only: xgboost on raw price")
    model = xgb.XGBRegressor(
        tree_method="hist", device=final["device"], n_jobs=final["train_threads"],
        enable_categorical=final["encoder"]["encoding"] == "native",
        random_state=cfg["project"]["random_state"],
        # price rules from design.json: e.g. more miles can never raise the price
        monotone_constraints=final.get("monotone_constraints"),
        **{**final["params"], **(overrides or {})})
    return Pipeline([("builder", CarFeatureBuilder()),
                     ("encoder", FeatureEncoder(**final["encoder"])),
                     ("model", model)])


def cross_validate(X: pd.DataFrame, y: pd.Series,
                   config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """K-fold CV of the production pipeline.

    Args:
        X: Training features.
        y: Training prices.
        config: Optional pre-loaded config.

    Returns:
        ``(per_fold_metrics, out_of_fold_predictions)``.
    """
    cfg = config or get_config()
    num_folds, scoring = get_default("NUM_FOLDS"), get_default("SCORING")
    oof = np.zeros(len(X))
    rows = []
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=get_default("CV_SEED"))
    for i, (tr, va) in enumerate(kf.split(X), 1):
        pipe = build_pipeline(cfg).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = np.clip(pipe.predict(X.iloc[va]), 0, None)
        m = regression_metrics(y.iloc[va], oof[va])
        train = regression_metrics(y.iloc[tr], np.clip(pipe.predict(X.iloc[tr]), 0, None))
        rows.append({"fold": i, "r2": m["r2"], "mae": m["mae"], "rmse": m["rmse"],
                     "train_r2": train["r2"], "train_mae": train["mae"],
                     "train_rmse": train["rmse"]})
        log.info("CV fold %d/%d: R2=%.4f (train %.4f) RMSE=$%.0f", i, num_folds, m["r2"],
                 train["r2"], m["rmse"])
    folds = pd.DataFrame(rows)
    log.info("CV %s: mean %.4f", scoring, folds[scoring].mean())
    return folds, oof


def build_input_schema(X_train: pd.DataFrame, config: dict[str, Any] | None = None
                       ) -> dict[str, Any]:
    """Describe valid inputs for the app: category levels, ranges, models per make.

    Args:
        X_train: Training features (already cleaned).
        config: Optional pre-loaded config.

    Returns:
        JSON-serialisable schema dict.
    """
    cfg = config or get_config()
    d = cfg["data"]
    X = X_train.copy()
    for c in d["categorical_columns"]:
        X[c] = X[c].astype(str).str.strip().str.lower()
    cats = {c: sorted(X[c].dropna().unique().tolist())
            for c in d["categorical_columns"] if c != "model"}
    top_n = cfg["app"]["top_models_per_make"]
    models_per_make = {mk: grp["model"].value_counts().head(top_n).index.tolist()
                       for mk, grp in X.groupby("make")}
    numeric = {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                   "median": float(X[c].median())} for c in d["numeric_columns"]}
    return {"categories": cats, "models_per_make": models_per_make,
            "known_models": sorted(X["model"].unique().tolist()), "numeric": numeric}


def relative_error_interval(y_true: pd.Series, y_pred: np.ndarray,
                            config: dict[str, Any] | None = None) -> dict[str, float]:
    """Quantiles of ``actual / predicted``, used to show a realistic price range."""
    cfg = config or get_config()
    lo, hi = cfg["evaluation"]["prediction_interval_quantiles"]
    ratio = np.asarray(y_true, float) / np.clip(np.asarray(y_pred, float), cfg["evaluation"]["interval_price_floor"], None)
    return {"low_q": lo, "high_q": hi, "low_ratio": float(np.quantile(ratio, lo)),
            "high_ratio": float(np.quantile(ratio, hi))}


def train(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cross-validate, fit on the full training split, score the test split, export.

    The price range shown by the app comes from out-of-fold predictions, so the
    test split is used only for the final report.

    Args:
        config: Optional pre-loaded config.

    Returns:
        The metadata dictionary written to ``model_metadata.json``.
    """
    cfg = config or get_config()
    final = cfg["final_model"]
    data = load_split()
    X, y = data["X_train"], data["y_train"]

    folds, oof = cross_validate(X, y, cfg)
    t0 = time.perf_counter()
    pipe = build_pipeline(cfg).fit(X, y)
    fit_seconds = time.perf_counter() - t0
    # the rules are already inside the trees; XGBoost cannot re-apply a name-keyed dict
    # when parameters change, so drop it before switching to inference settings
    pipe.named_steps["model"].monotone_constraints = None
    # inference runs on CPU with few threads (lowest latency for small requests)
    pipe.set_params(model__device="cpu", model__n_jobs=final["inference_threads"])

    test_metrics = regression_metrics(data["y_test"],
                                      np.clip(pipe.predict(data["X_test"]), 0, None))
    train_metrics = regression_metrics(y, np.clip(pipe.predict(X), 0, None))
    log.info("Full-train fit %.1fs | TEST R2=%.4f MAE=$%.0f RMSE=$%.0f", fit_seconds,
             test_metrics["r2"], test_metrics["mae"], test_metrics["rmse"])

    model_path = resolve_path("best_model", cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / 1e6
    log.info("Saved %s (%.1f MB)", model_path, size_mb)

    meta = {
        "model": final["algorithm"], "target": final["target"], "encoder": final["encoder"],
        "params": final["params"], "train_device": final["device"],
        "monotone_constraints": final.get("monotone_constraints"),
        "cv_metrics": {**{k: float(folds[k].mean()) for k in folds.columns if k != "fold"},
                       "r2_std": float(folds["r2"].std(ddof=0))},
        "cv_folds": folds.to_dict("records"),
        "train_metrics": train_metrics, "test_metrics": test_metrics,
        "prediction_interval": relative_error_interval(y, oof, cfg),
        "rows": {"train": len(X), "test": len(data["X_test"])},
        "fit_seconds": fit_seconds, "model_size_mb": size_mb,
        "input_columns": cfg["data"]["input_columns"],
        "input_schema": build_input_schema(X, cfg),
        "exported_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    save_json(meta, resolve_path("model_metadata", cfg))
    from src.main.compatibility import save_compatibility

    save_compatibility(X, cfg)  # which details go together, for input checks
    return meta


if __name__ == "__main__":
    train()
