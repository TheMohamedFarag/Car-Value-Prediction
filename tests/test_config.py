"""Configuration, logging and "one production model" tests."""
from __future__ import annotations

import subprocess
import sys

import pytest

from src.conf.config import PROJECT_ROOT, get_config, resolve_path


def test_config_has_required_sections() -> None:
    cfg = get_config()
    for key in ("project", "paths", "data", "final_model", "cross_validation",
                "evaluation", "app"):
        assert key in cfg


def test_exactly_one_production_model() -> None:
    cfg = get_config()
    assert cfg["final_model"]["algorithm"] == "xgboost" and cfg["final_model"]["params"]
    assert not {"models", "training", "gpu"} & set(cfg)


def test_resolve_path_is_absolute_under_root() -> None:
    p = resolve_path("best_model")
    assert p.is_absolute() and PROJECT_ROOT in p.parents


def test_resolve_path_unknown_key() -> None:
    with pytest.raises(KeyError):
        resolve_path("does_not_exist")


def test_logger_writes_to_log_file() -> None:
    from src.utils.logger import get_logger

    get_logger("test").info("logger smoke test")
    assert resolve_path("log_file").exists()


def test_prediction_loads_no_benchmark_dependencies() -> None:
    """A fresh process that predicts must not import losing libraries or experiments."""
    if not resolve_path("best_model").exists():
        pytest.skip("best_model.pkl not trained yet")
    code = (
        "import sys\n"
        "from src.main.predict import predict_price\n"
        "r = predict_price({'make': 'toyota', 'model': 'camry', 'year': 2015, 'mileage': 90000})\n"
        "assert r.price[0] > 0\n"
        "bad = [m for m in ('lightgbm', 'catboost', 'optuna', 'experiments', "
        "'06_machine_learning') if m in sys.modules]\n"
        "assert not bad, bad\n")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=PROJECT_ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]


def test_get_default_reads_design_json() -> None:
    from src.conf.config import NUM_FOLDS, SCORING, get_default

    cfg = get_config()
    assert NUM_FOLDS == cfg["cross_validation"]["folds"] == get_default("NUM_FOLDS")
    assert SCORING == get_default("SCORING") == "r2"
    with pytest.raises(KeyError):
        get_default("NOPE")
