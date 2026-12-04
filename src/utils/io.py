"""Small I/O helpers shared by training, evaluation and the app."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.conf.config import get_config, resolve_path
from src.utils.logger import get_logger

log = get_logger(__name__)


def load_split(path: Path | None = None) -> dict[str, Any]:
    """Load Member 3's frozen train/test split (``src/resources/data/split_data.pkl``).

    Args:
        path: Optional override of ``paths.split_data``.

    Returns:
        Dict with ``X_train``, ``X_test`` (DataFrames) and ``y_train``, ``y_test`` (Series).

    Raises:
        FileNotFoundError: If the split file is missing.
    """
    p = path or resolve_path("split_data")
    if not p.exists():
        raise FileNotFoundError(f"Split file not found: {p}. Pull Member 3's branch first.")
    data = joblib.load(p)
    log.info("Loaded split %s: train=%s test=%s", p.name, data["X_train"].shape,
             data["X_test"].shape)
    return data


def subsample(X: pd.DataFrame, y: pd.Series, n: int | None,
              random_state: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return a reproducible random subsample of ``n`` rows (or the input if ``n`` is None).

    Args:
        X: Features.
        y: Target aligned with ``X``.
        n: Number of rows to keep; ``None`` or ``>= len(X)`` keeps everything.
        random_state: Seed; defaults to ``project.random_state``.

    Returns:
        ``(X_sub, y_sub)``.
    """
    if not n or n >= len(X):
        return X, y
    seed = get_config()["project"]["random_state"] if random_state is None else random_state
    idx = np.random.RandomState(seed).choice(len(X), n, replace=False)
    return X.iloc[idx], y.iloc[idx]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def save_json(obj: dict[str, Any], path: Path) -> Path:
    """Write ``obj`` as pretty JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    log.info("Saved %s", path)
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
