"""The inference normaliser must stay identical to the training-data cleaning script."""
from __future__ import annotations

import ast
import re
from typing import Any

from src.conf.config import PROJECT_ROOT
from src.main.text_normalize import MAKE_MAP, normalize_make, normalize_model
from src.utils.legacy import load_fe

SAMPLES = [("ford", "F 150 XLT"), ("ford", "f150"), ("ford", "ford f-150 lariat"),
           ("toyota", "Camry SE 4dr Sedan"), ("toyota", "RAV 4"), ("honda", "CR V EX-L"),
           ("bmw", "3 Series"), ("mercedes-benz", "C Class C300"), ("mazda", "CX5"),
           ("unknown", "civic!!! clean title"), ("jeep", "wrangler   unlimited"),
           ("toyota", "unknown"), ("toyota", "suv")]


def _original() -> tuple[dict[str, str], Any]:
    """Extract MAKE_MAP and normalize_model from the script without running it."""
    tree = ast.parse((PROJECT_ROOT / "src" / "data_cleaning.py").read_text(encoding="utf-8"))
    make_map, func = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "MAKE_MAP":
            make_map = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "normalize_model":
            ns: dict[str, Any] = {"re": re}
            exec(compile(ast.Module([node], []), "data_cleaning", "exec"), ns)
            func = ns["normalize_model"]
    assert make_map is not None and func is not None
    return make_map, func


def test_make_map_matches_cleaning_script() -> None:
    assert MAKE_MAP == _original()[0]


def test_model_rule_matches_cleaning_script() -> None:
    original = _original()[1]
    for make, model in SAMPLES:
        row = {"make": make, "model": re.sub(r"\s+", " ", model.strip().lower())}
        assert normalize_model(make, model) == original(row), (make, model)


def test_aliases() -> None:
    assert normalize_make("  Chevy ") == "chevrolet"
    assert normalize_make("VW") == "volkswagen"


def test_idempotent_on_training_rows(split: dict[str, Any]) -> None:
    """Normalising already-clean training rows must not change what the model sees."""
    fe = load_fe()
    X = split["X_train"].head(5000)
    again = X.copy()
    again["model"] = [normalize_model(m, md) for m, md in zip(X["make"], X["model"])]
    same = fe.basic_clean(X)["model"].to_numpy() == fe.basic_clean(again)["model"].to_numpy()
    assert same.mean() > 0.995, f"{(~same).sum()} rows changed"
