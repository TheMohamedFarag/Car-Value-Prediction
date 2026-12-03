"""Central configuration access for the whole project.

Every tunable value (paths, hyperparameters, thresholds) lives in
``src/conf/design.json``. Code never hardcodes them; it calls :func:`get_config`
and :func:`resolve_path` instead.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

#: Repository root (…/Car-Value-Prediction). ``src/conf/config.py`` -> parents[2].
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

#: Default location of the JSON config; override with env var ``CVP_CONFIG``.
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "design.json"


@lru_cache(maxsize=4)
def _load(path_str: str) -> dict[str, Any]:
    with open(path_str, encoding="utf-8") as fh:
        return json.load(fh)


def get_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return the parsed ``design.json`` (cached after the first read).

    Args:
        path: Optional explicit config file. Falls back to ``$CVP_CONFIG`` and
            then to ``src/conf/design.json``.

    Returns:
        The configuration as a nested dictionary. Treat it as read-only.
    """
    chosen = path or os.environ.get("CVP_CONFIG") or DEFAULT_CONFIG_PATH
    return _load(str(Path(chosen).resolve()))


def resolve_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """Turn a ``paths.<key>`` entry into an absolute path under the project root.

    Args:
        key: Name of an entry in the ``paths`` section, e.g. ``"best_model"``.
        config: Optional pre-loaded config.

    Returns:
        Absolute :class:`~pathlib.Path`.

    Raises:
        KeyError: If ``key`` is not defined in ``paths``.
    """
    cfg = config or get_config()
    if key not in cfg["paths"]:
        raise KeyError(f"'{key}' is not defined in design.json -> paths")
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


#: Named defaults: ``NAME -> (section, key)`` in ``design.json``.
_DEFAULTS: dict[str, tuple[str, str]] = {
    "NUM_FOLDS": ("cross_validation", "folds"),
    "SCORING": ("cross_validation", "scoring"),
    "CV_SEED": ("cross_validation", "seed"),
    "RANDOM_STATE": ("project", "random_state"),
    "TARGET": ("project", "target"),
}


def get_default(name: str) -> Any:
    """Return one named default from ``design.json``.

    Args:
        name: ``NUM_FOLDS``, ``SCORING``, ``CV_SEED``, ``RANDOM_STATE`` or ``TARGET``.

    Returns:
        The configured value.

    Raises:
        KeyError: If ``name`` is not a known default.
    """
    section, key = _DEFAULTS[name]
    return get_config()[section][key]


NUM_FOLDS: int = get_default("NUM_FOLDS")
SCORING: str = get_default("SCORING")
