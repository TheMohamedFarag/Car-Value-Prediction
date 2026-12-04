"""Project-wide logging setup (replaces ``print``).

All modules call ``get_logger(__name__)``. Records go to the console and to
the file named by ``paths.log_file`` in ``design.json`` (``logs.log``),
with timestamp, level, module, function name and line number.
"""
from __future__ import annotations

import logging
import warnings
from logging.handlers import RotatingFileHandler

from src.conf.config import get_config, resolve_path

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    cfg = get_config()
    log_path = resolve_path("log_file", cfg)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(cfg["logging"]["format"])
    file_handler = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=3,
                                       encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)

    root = logging.getLogger("cvp")
    root.setLevel(cfg["logging"]["level"])
    root.addHandler(file_handler)
    root.addHandler(console)
    root.propagate = False
    _CONFIGURED = True


def quiet_third_party_warnings() -> None:
    """Hide two known notices from library internals that we cannot change.

    category_encoders still sets a deprecated pandas option, and scikit-learn
    warns about parameters of ``TargetEncoder`` stored inside the saved model.
    Every other warning is left visible.
    """
    warnings.filterwarnings("ignore", message=r".*future\.no_silent_downcasting.*")
    warnings.filterwarnings("ignore", category=FutureWarning,
                            message=r".*TargetEncoder\.shuffle.*")


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to ``logs.log`` and the console.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A child of the ``cvp`` logger.
    """
    _configure_root()
    return logging.getLogger(f"cvp.{name}")
