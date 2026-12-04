"""Bridge to Member 3's feature engineering without rewriting it.

``05_feature_engineering.py`` starts with a digit, so it cannot be imported with
a normal ``import`` statement. The pickled model also references it by that exact
module name, so it must be importable before ``joblib.load``.
"""
from __future__ import annotations

import importlib
import sys
from types import ModuleType

from src.conf.config import get_config, resolve_path

FE_MODULE = "05_feature_engineering"


def ensure_legacy_on_path() -> None:
    """Put the folder holding Member 3's scripts on ``sys.path`` (idempotent)."""
    src_dir = str(resolve_path("legacy_src_dir", get_config()))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def load_fe() -> ModuleType:
    """Import and return ``05_feature_engineering`` (``CarPreprocessor``, ``basic_clean``)."""
    ensure_legacy_on_path()
    return importlib.import_module(FE_MODULE)
