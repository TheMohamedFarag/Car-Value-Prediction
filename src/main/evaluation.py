"""Model evaluation: metrics, residual/error analysis, trials and diagnostic plots.

Workflow-chart mapping: ``09_model_evaluation.ipynb`` + ``evaluation.py`` (Member 4).

Run from the repo root:  ``python -m src.main.evaluation``
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: works in scripts, tests and Docker
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator  # noqa: E402
from sklearn.metrics import (mean_absolute_error, mean_squared_error,  # noqa: E402
                             median_absolute_error, r2_score)

from src.conf.config import PROJECT_ROOT, get_config, resolve_path  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)


# --------------------------------------------------------------------- metrics
def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute MAE, RMSE, R2, median AE and MAPE (rows with price >= $1,000).

    Args:
        y_true: True prices in dollars.
        y_pred: Predicted prices in dollars.

    Returns:
        Dict with keys ``mae``, ``rmse``, ``r2``, ``median_ae``, ``mape_pct``, ``n``.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"y_true {yt.shape} and y_pred {yp.shape} must be equal, non-empty")
    floor = get_config()["evaluation"]["mape_price_floor"]
    big = yt >= floor
    mape = float(np.mean(np.abs(yp[big] - yt[big]) / yt[big]) * 100) if big.any() else float("nan")
    return {"mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)),
            "median_ae": float(median_absolute_error(yt, yp)),
            "mape_pct": mape,
            "n": int(yt.size)}


def prediction_frame(X: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray,
                     config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Join features, truth and predictions with residual columns for error analysis.

    Args:
        X: Raw features.
        y_true: True prices.
        y_pred: Predictions aligned with ``X``.
        config: Optional pre-loaded config.

    Returns:
        DataFrame with ``y_true, y_pred, residual, abs_error, pct_error, price_band``.
    """
    cfg = config or get_config()
    df = X.copy()
    df["y_true"] = np.asarray(y_true, dtype=float)
    df["y_pred"] = np.asarray(y_pred, dtype=float)
    df["residual"] = df["y_pred"] - df["y_true"]          # >0 = over-prediction
    df["abs_error"] = df["residual"].abs()
    ev = cfg["evaluation"]
    df["pct_error"] = df["abs_error"] / df["y_true"].clip(lower=ev["mape_price_floor"]) * 100
    bands = cfg["evaluation"]["price_bands"]
    labels = [f"${a/1000:g}k-{b/1000:g}k" if b < 1e8 else f"${a/1000:g}k+"
              for a, b in zip(bands[:-1], bands[1:])]
    df["price_band"] = pd.cut(df["y_true"], bins=bands, labels=labels, right=False)
    df["year_bucket"] = pd.cut(df["year"], bins=ev["year_bins"], labels=ev["year_labels"],
                               right=False)
    return df


def segment_errors(frame: pd.DataFrame, by: str, top_n: int | None = None) -> pd.DataFrame:
    """MAE, RMSE, bias and count per segment (e.g. ``price_band``, ``make``).

    Args:
        frame: Output of :func:`prediction_frame`.
        by: Column to group on.
        top_n: Keep only the ``top_n`` most frequent segments.

    Returns:
        DataFrame indexed by segment.
    """
    g = frame.groupby(by, observed=True)
    out = pd.DataFrame({"n": g.size(),
                        "mae": g["abs_error"].mean(),
                        "rmse": g["residual"].apply(lambda r: float(np.sqrt(np.mean(r ** 2)))),
                        "bias": g["residual"].mean(),
                        "median_pct_error": g["pct_error"].median()})
    if top_n:
        out = out.sort_values("n", ascending=False).head(top_n)
    return out.round(2)


def worst_predictions(frame: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Rows with the largest absolute error (useful for spotting data issues)."""
    cols = ["make", "model", "year", "mileage", "condition", "title_status",
            "y_true", "y_pred", "abs_error"]
    return frame.sort_values("abs_error", ascending=False)[cols].head(n)


# --------------------------------------------------------------------- trials
def bootstrap_metrics(y_true: Any, y_pred: Any, n_trials: int | None = None,
                      random_state: int | None = None) -> pd.DataFrame:
    """Resample the test set ``n_trials`` times to get confidence intervals.

    Args:
        y_true: True prices.
        y_pred: Predictions.
        n_trials: Number of bootstrap resamples (default from config).
        random_state: Seed (default ``project.random_state``).

    Returns:
        One row per trial with ``mae``, ``rmse``, ``r2``.
    """
    cfg = get_config()
    n_trials = n_trials or cfg["evaluation"]["bootstrap_trials"]
    rng = np.random.default_rng(cfg["project"]["random_state"] if random_state is None
                                else random_state)
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    rows = []
    for _ in range(n_trials):
        idx = rng.integers(0, len(yt), len(yt))
        m = regression_metrics(yt[idx], yp[idx])
        rows.append({k: m[k] for k in ("mae", "rmse", "r2")})
    return pd.DataFrame(rows)


def summarize_trials(trials: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean, std and 95% interval of each metric column."""
    return {c: {"mean": float(trials[c].mean()), "std": float(trials[c].std()),
                "ci_low": float(trials[c].quantile(0.025)),
                "ci_high": float(trials[c].quantile(0.975))} for c in trials.columns}


# --------------------------------------------------------------------- plots
def _save(fig: plt.Figure, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_pred_vs_actual(frame: pd.DataFrame, out_dir: Path) -> Path:
    """Scatter of predicted vs actual price (log-log) with the ideal y=x line."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    s = frame.sample(min(len(frame), 15000), random_state=0)
    ax.scatter(s["y_true"].clip(lower=100), s["y_pred"].clip(lower=100), s=4, alpha=0.25)
    lim = [100, max(s["y_true"].max(), s["y_pred"].max())]
    ax.plot(lim, lim, color="crimson", lw=1.5, label="perfect prediction")
    ax.set(xscale="log", yscale="log", xlabel="Actual price ($)", ylabel="Predicted price ($)",
           title="Predicted vs actual (test set)")
    ax.legend()
    return _save(fig, "pred_vs_actual.png", out_dir)


def plot_residuals(frame: pd.DataFrame, out_dir: Path) -> Path:
    """Residual histogram and residuals vs predicted value."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    r = frame["residual"].clip(*frame["residual"].quantile([0.005, 0.995]))
    axes[0].hist(r, bins=80, color="steelblue")
    axes[0].axvline(0, color="crimson")
    axes[0].set(title="Residual distribution (pred - actual)", xlabel="$", ylabel="count")
    s = frame.sample(min(len(frame), 15000), random_state=0)
    axes[1].scatter(s["y_pred"].clip(lower=100), s["residual"], s=4, alpha=0.25)
    axes[1].axhline(0, color="crimson")
    axes[1].set(xscale="log", title="Residuals vs predicted", xlabel="Predicted ($)",
                ylabel="Residual ($)")
    return _save(fig, "residuals.png", out_dir)


def plot_segment(seg: pd.DataFrame, title: str, name: str, out_dir: Path) -> Path:
    """Bar chart of MAE (and bias) per segment."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(seg))
    ax.bar(x - 0.2, seg["mae"], width=0.4, label="MAE")
    ax.bar(x + 0.2, seg["bias"], width=0.4, label="Bias (mean residual)")
    ax.set_xticks(x, [str(i) for i in seg.index], rotation=45, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title=title, ylabel="$")
    ax.legend()
    return _save(fig, name, out_dir)


def feature_importance(estimator: BaseEstimator, top_n: int = 20) -> pd.Series | None:
    """Model-native feature importances mapped to feature names, if available."""
    try:
        model = estimator.named_steps["model"]
        imp = pd.Series(np.asarray(model.feature_importances_, dtype=float),
                        index=list(model.feature_names_in_))
        return imp.sort_values(ascending=False).head(top_n)
    except Exception as exc:  # importance is a nice-to-have
        log.warning("Feature importance unavailable: %s", exc)
        return None


def plot_feature_importance(imp: pd.Series, out_dir: Path) -> Path:
    """Horizontal bar chart of the top feature importances."""
    fig, ax = plt.subplots(figsize=(7, 6))
    imp[::-1].plot.barh(ax=ax, color="teal")
    ax.set(title="Top feature importances", xlabel="importance")
    return _save(fig, "feature_importance.png", out_dir)


def plot_cv_trials(cv_df: pd.DataFrame, boot: pd.DataFrame, out_dir: Path) -> Path:
    """R2 per CV fold and bootstrap R2 distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(cv_df["fold"].astype(str), cv_df["r2"], color="slateblue")
    axes[0].set(title="R2 per CV fold", xlabel="fold", ylim=(0, 1))
    axes[1].hist(boot["r2"], bins=30, color="darkorange")
    axes[1].set(title="Test R2 over bootstrap trials", xlabel="R2")
    return _save(fig, "trials_r2.png", out_dir)


# --------------------------------------------------------------------- market
def build_market_summary(X: pd.DataFrame, y: pd.Series,
                         config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate the training listings for the dashboard's market page.

    Only grouped counts and medians are kept, so the app needs no raw data.

    Args:
        X: Cleaned training features.
        y: Training prices.
        config: Optional pre-loaded config.

    Returns:
        JSON-serialisable dict of chart tables.
    """
    cfg = (config or get_config())["market"]
    df = X.copy()
    df["price"] = np.asarray(y, dtype=float)
    df["make"] = df["make"].astype(str).str.replace("_", " ")
    floor = cfg["min_group"]

    def medians(by: str, frame: pd.DataFrame = df) -> list[dict[str, Any]]:
        g = frame.groupby(by, observed=True)["price"].agg(["size", "median"])
        g = g[g["size"] >= floor].reset_index()
        return [{by: (int(v) if by == "year" else str(v)), "listings": int(n),
                 "median_price": float(m)}
                for v, n, m in zip(g[by], g["size"], g["median"])]

    def banded(column: str, edges: list[int], unit: str) -> list[dict[str, Any]]:
        labels = [f"{a // 1000}-{b // 1000}k" if b < edges[-1] else f"{a // 1000}k+"
                  for a, b in zip(edges[:-1], edges[1:])]
        band = pd.cut(df[column], bins=edges, labels=labels, right=False)
        g = df.groupby(band, observed=False)["price"].agg(["size", "median"])
        return [{"band": f"{unit}{i}", "order": n, "listings": int(r["size"]),
                 "median_price": float(r["median"]) if r["size"] else 0.0}
                for n, (i, r) in enumerate(g.iterrows())]

    top = df["make"].value_counts().head(cfg["top_makes"]).index
    by_make_year = {m: medians("year", df[df["make"] == m]) for m in top}
    return {
        "listings": int(len(df)),
        "median_price": float(df["price"].median()),
        "median_mileage": float(df["mileage"].median()),
        "median_year": int(df["year"].median()),
        "price_bands": banded("price", cfg["price_bins"], "$"),
        "mileage_bands": banded("mileage", cfg["mileage_bins"], ""),
        "by_year": medians("year"),
        "by_make": [r for r in medians("make") if r["make"] in set(top)],
        "by_condition": medians("condition"),
        "by_type": medians("type"),
        "by_make_year": by_make_year,
    }


# --------------------------------------------------------------------- pipeline
def run_evaluation() -> dict[str, Any]:
    """Full evaluation of ``best_model.pkl`` on the test split; writes report + figures.

    Returns:
        The evaluation report dict (also saved to ``paths.evaluation_json``).
    """
    from src.main.predict import load_metadata, load_model
    from src.utils.io import load_split, save_json

    cfg = get_config()
    fig_dir = resolve_path("figures_dir", cfg)
    model, meta = load_model(), load_metadata()
    data = load_split()
    pred = np.clip(model.predict(data["X_test"]), 0, None)
    frame = prediction_frame(data["X_test"], data["y_test"], pred, cfg)
    metrics = regression_metrics(data["y_test"], pred)
    log.info("Test metrics for %s: %s", meta["model"], metrics)

    boot = bootstrap_metrics(data["y_test"], pred)
    report: dict[str, Any] = {
        "model": meta["model"], "test_metrics": metrics,
        "bootstrap": summarize_trials(boot),
        "by_price_band": segment_errors(frame, "price_band").reset_index().to_dict("records"),
        "by_year_bucket": segment_errors(frame, "year_bucket").reset_index().to_dict("records"),
        "by_make_top": segment_errors(frame, "make", cfg["evaluation"]["top_n_makes"])
        .reset_index().to_dict("records"),
        "worst_predictions": worst_predictions(frame).to_dict("records"),
        "figures": [],
    }
    figs = [plot_pred_vs_actual(frame, fig_dir), plot_residuals(frame, fig_dir),
            plot_segment(segment_errors(frame, "price_band"), "Error by price band",
                         "error_by_price_band.png", fig_dir),
            plot_segment(segment_errors(frame, "year_bucket"), "Error by model year",
                         "error_by_year.png", fig_dir),
            plot_segment(segment_errors(frame, "make", cfg["evaluation"]["top_n_makes"]),
                         "Error by make (most common)", "error_by_make.png", fig_dir)]
    imp = feature_importance(model)
    if imp is not None:
        figs.append(plot_feature_importance(imp, fig_dir))
        report["feature_importance"] = imp.round(5).to_dict()

    # K-fold trials recorded by src/main/model.py with the same production pipeline
    cv_df = pd.DataFrame(meta["cv_folds"])
    report["cv_trials"] = {"folds": meta["cv_folds"],
                           "summary": summarize_trials(cv_df[["mae", "rmse", "r2"]])}
    figs.append(plot_cv_trials(cv_df, boot, fig_dir))

    report["figures"] = [p.relative_to(PROJECT_ROOT).as_posix() for p in figs]
    save_json(build_market_summary(data["X_train"], data["y_train"], cfg),
              resolve_path("market_summary", cfg))
    pred_path = resolve_path("test_predictions_csv", cfg)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    frame[["y_true", "y_pred", "residual", "abs_error"]].to_csv(pred_path, index_label="row_index")
    save_json(report, resolve_path("evaluation_json", cfg))
    return report


if __name__ == "__main__":
    run_evaluation()
