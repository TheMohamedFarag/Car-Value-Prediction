"""Inference-time copy of the make / model normalisation used to clean the training data.

``src/data_cleaning.py`` is a script (it runs on import), so its two rules are
mirrored here. ``tests/test_normalize.py`` reads the original file and fails if
the two ever drift apart.
"""
from __future__ import annotations

import re

MAKE_MAP: dict[str, str] = {
    "chevy": "chevrolet",
    "vw": "volkswagen",
    "mercedes": "mercedes-benz",
    "mercedesbenz": "mercedes-benz",
    "infinity": "infiniti",
    "landrover": "land rover",
    "rover": "land rover",
    "alfa": "alfa-romeo",
    "alfa romeo": "alfa-romeo",
    "aston": "aston martin",
    "harley": "harley-davidson",
}

_CODE_RULES = [(r"\bf[\s\-]?150\b", "f-150"), (r"\bf[\s\-]?250\b", "f-250"),
               (r"\bf[\s\-]?350\b", "f-350"), (r"\brav[\s\-]?4\b", "rav4"),
               (r"\bcr[\s\-]?v\b", "cr-v"), (r"\bhr[\s\-]?v\b", "hr-v"),
               (r"\bcx[\s\-]?5\b", "cx-5"), (r"\bcx[\s\-]?9\b", "cx-9"),
               (r"\b3[\s\-]?series\b", "3-series"), (r"\b5[\s\-]?series\b", "5-series"),
               (r"\bc[\s\-]?class\b", "c-class"), (r"\be[\s\-]?class\b", "e-class")]

_NOISE_TOKENS = {"4dr", "2dr", "sedan", "suv", "awd", "4wd", "fwd", "rwd", "clean", "title"}


def normalize_make(make: str) -> str:
    """Lower-case, collapse spaces and map brand aliases (``chevy`` -> ``chevrolet``)."""
    cleaned = re.sub(r"\s+", " ", str(make).strip().lower())
    return MAKE_MAP.get(cleaned, cleaned)


def normalize_model(make: str, model: str) -> str:
    """Normalise a model name the way the training data was cleaned.

    Args:
        make: Already-normalised make.
        model: Raw model text typed by a user.

    Returns:
        At most two tokens, with brand prefix and ad words removed.
    """
    model = re.sub(r"\s+", " ", str(model).strip().lower())
    if model in ("", "unknown"):
        return "unknown"
    if make != "unknown" and model.startswith(make + " "):
        model = model[len(make) + 1:].strip()
    model = re.sub(r"[^a-z0-9\s\-]", " ", model)
    model = re.sub(r"\s+", " ", model).strip()
    for pattern, repl in _CODE_RULES:
        model = re.sub(pattern, repl, model)
    tokens = [t for t in model.split(" ") if t and t not in _NOISE_TOKENS]
    return " ".join(tokens[:2]) if tokens else "unknown"
