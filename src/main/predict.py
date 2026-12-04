"""Inference layer: load the saved model, validate raw inputs, predict prices.

Used by ``streamlit_app.py``, the robustness checks and the tests. The single
production path is::

    raw input -> validate_input (cleaning + the training data's make/model rules)
              -> CarFeatureBuilder -> FeatureEncoder -> final model -> price

Everything after ``validate_input`` is saved inside ``best_model.pkl``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src.conf.config import get_config, resolve_path
from src.main.compatibility import load_compatibility
from src.main.text_normalize import normalize_make, normalize_model
from src.utils.io import load_json
from src.utils.legacy import ensure_legacy_on_path, load_fe
from src.utils.logger import get_logger

log = get_logger(__name__)

# Member 3's features treat 10 miles or less as a made-up "placeholder" odometer value,
# which would price a 0-mile car below a 50-mile one. Such inputs are priced as 11 miles.
LOWEST_REAL_MILEAGE = 11

RecordsLike = pd.DataFrame | Mapping[str, Any] | Iterable[Mapping[str, Any]]


@dataclass
class PredictionResult:
    """Predictions plus a plausible price range and any input warnings."""

    price: np.ndarray
    low: np.ndarray
    high: np.ndarray
    warnings: list[str] = field(default_factory=list)
    clean_input: pd.DataFrame | None = None
    asking: np.ndarray | None = None
    verdicts: list[str | None] | None = None
    issues: list[list[str]] | None = None

    def to_frame(self) -> pd.DataFrame:
        """Return the validated inputs with ``predicted_price, price_low, price_high``."""
        df = self.clean_input.copy() if self.clean_input is not None else pd.DataFrame()
        df["predicted_price"] = self.price.round(0)
        df["price_low"] = self.low.round(0)
        df["price_high"] = self.high.round(0)
        if self.issues is not None:
            df["consistency"] = ["ok" if not i else "; ".join(i) for i in self.issues]
        if self.verdicts is not None:
            df["asking_price"] = self.asking
            df["difference"] = (self.asking - self.price).round(0)
            df["verdict"] = self.verdicts
        return df


@lru_cache(maxsize=2)
def load_model(path: str | None = None) -> BaseEstimator:
    """Load ``best_model.pkl`` once (Member 3's modules are put on the path first).

    Args:
        path: Optional override of ``paths.best_model``.

    Returns:
        The fitted pipeline with a ``predict(DataFrame) -> dollars`` method.

    Raises:
        FileNotFoundError: If the model has not been trained/exported yet.
    """
    p = Path(path) if path else resolve_path("best_model")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python -m src.main.model` first.")
    ensure_legacy_on_path()
    model = joblib.load(p)
    log.info("Loaded model %s", p)
    return model


@lru_cache(maxsize=2)
def load_metadata(path: str | None = None) -> dict[str, Any]:
    """Load ``model_metadata.json`` (schema, metrics, interval ratios)."""
    return load_json(Path(path) if path else resolve_path("model_metadata"))


def _tidy_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Match column names loosely (``" Title Status "`` -> ``title_status``)."""
    frame = frame.copy()
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    return frame.loc[:, ~frame.columns.duplicated()]


def _to_frame(records: RecordsLike) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return _tidy_columns(records)
    if isinstance(records, Mapping):
        return _tidy_columns(pd.DataFrame([dict(records)]))
    try:
        return _tidy_columns(pd.DataFrame(list(records)))
    except TypeError as exc:
        raise ValueError("Input must be a DataFrame, a dict, or a list of dicts.") from exc


def validate_input(records: RecordsLike, metadata: dict[str, Any] | None = None
                   ) -> tuple[pd.DataFrame, list[str]]:
    """Coerce raw user input into the 11-column frame the model expects.

    Rules (no row is ever silently dropped):
      * Missing columns are added (text -> ``"unknown"``, numbers -> training median).
      * Extra columns are ignored.
      * Text is trimmed and lower-cased; blanks/None/NaN become ``"unknown"``.
      * Make aliases and model names are normalised exactly like the training data
        (``chevy`` -> ``chevrolet``, ``F 150 XLT 4dr`` -> ``f150 xlt``); electric cars
        get ``cylinders = "none"``.
      * Numbers are parsed (``"85,000"`` -> 85000); unparseable values get the
        training median; out-of-range values are clipped to ``data.valid_ranges``.
      * Categories never seen in training are kept (the model treats them as unknown)
        but reported in the warnings.

    Args:
        records: DataFrame, single dict, or list of dicts.
        metadata: Optional model metadata (default: loaded from disk).

    Returns:
        ``(clean_frame, warnings)``.

    Raises:
        ValueError: If the input is empty or not tabular.
    """
    cfg = get_config()
    d = cfg["data"]
    meta = metadata or load_metadata()
    schema = meta["input_schema"]
    df = _to_frame(records)
    if df.empty:
        raise ValueError("Input has no rows.")
    warnings: list[str] = []

    missing = [c for c in d["input_columns"] if c not in df.columns]
    if missing:
        warnings.append(f"Missing columns filled with defaults: {missing}")
    extra = [c for c in df.columns if c not in d["input_columns"]]
    if extra:
        warnings.append(f"Ignored extra columns: {extra}")

    for c in d["categorical_columns"]:
        col = df[c] if c in df.columns else pd.Series([None] * len(df), index=df.index)
        col = col.astype("string").str.strip().str.lower()
        col = col.replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})
        if c == "cylinders":  # "none" is a real value here (electric cars)
            raw_cyl = df[c] if c in df.columns else col
            keep_none = raw_cyl.astype("string").str.strip().str.lower().eq("none").fillna(False)
            col = col.mask(keep_none.to_numpy(bool), "none")
        n_blank = int(col.isna().sum())
        if n_blank and c in df.columns:
            warnings.append(f"'{c}': {n_blank} blank value(s) set to '{d['missing_token']}'")
        df[c] = col.fillna(d["missing_token"]).astype(object)

    # same rules as src/data_cleaning.py followed by CarPreprocessor's basic_clean
    df["make"] = [normalize_make(m) for m in df["make"]]
    df["model"] = [normalize_model(m, md) for m, md in zip(df["make"], df["model"])]
    cleaned = load_fe().basic_clean(df[d["categorical_columns"]])
    for c in d["categorical_columns"]:
        df[c] = cleaned[c].astype(object)
    df.loc[df["fuel"] == "electric", "cylinders"] = "none"

    for c in d["categorical_columns"]:
        known = schema["categories"].get(c) if c != "model" else schema.get("known_models")
        if known is not None:
            unseen = sorted(set(df[c]) - set(known) - {d["missing_token"]})
            if unseen:
                warnings.append(f"'{c}': value(s) not seen in training {unseen[:5]}; "
                                "the estimate relies on the other details")

    for c in d["numeric_columns"]:
        raw = df[c] if c in df.columns else pd.Series([np.nan] * len(df), index=df.index)
        num = pd.to_numeric(raw.astype("string").str.replace(",", "", regex=False)
                            .str.strip(), errors="coerce").astype(float)
        bad = num.isna() | ~np.isfinite(num)
        if bad.any():
            med = schema["numeric"][c]["median"]
            if c in df.columns:
                warnings.append(f"'{c}': {int(bad.sum())} invalid value(s) replaced by "
                                f"training median {med:,.0f}")
            num = num.where(~bad, med)
        lo, hi = d["valid_ranges"][c]
        out = (num < lo) | (num > hi)
        if out.any():
            warnings.append(f"'{c}': {int(out.sum())} value(s) outside [{lo}, {hi}] clipped")
            num = num.clip(lo, hi)
        rng = schema["numeric"][c]
        beyond = (num < rng["min"]) | (num > rng["max"])
        if beyond.any():
            warnings.append(f"'{c}': {int(beyond.sum())} value(s) outside the training range "
                            f"{rng['min']:,.0f}-{rng['max']:,.0f}; the estimate is an extrapolation")
        df[c] = num.round().astype("int64")

    clean = df[d["input_columns"]].reset_index(drop=True)
    for w in warnings:
        log.warning("Input validation: %s", w)
    return clean, warnings


def price_verdict(asking: float | None, predicted: float,
                  config: dict[str, Any] | None = None) -> str | None:
    """Compare an asking price with the model's fair price.

    Args:
        asking: Seller's asking price in dollars (``None`` or NaN if unknown).
        predicted: Model's estimate in dollars.
        config: Optional pre-loaded config.

    Returns:
        ``"Good Deal"``, ``"Fair Price"``, ``"Overpriced"``, or ``None`` when
        either price is missing or not positive.
    """
    rules = (config or get_config())["verdict"]
    if asking is None or not np.isfinite(asking) or asking <= 0 or predicted <= 0:
        return None
    ratio = asking / predicted
    if ratio <= rules["good_deal_below"]:
        return "Good Deal"
    if ratio >= rules["overpriced_above"]:
        return "Overpriced"
    return "Fair Price"


def predict_price(records: RecordsLike, model: BaseEstimator | None = None,
                  metadata: dict[str, Any] | None = None) -> PredictionResult:
    """Validate ``records`` and return predicted prices with a plausible range.

    Args:
        records: Raw car specs (DataFrame / dict / list of dicts). An optional
            ``asking_price`` field adds a Good Deal / Fair Price / Overpriced verdict.
        model: Optional fitted model (default: ``load_model()``).
        metadata: Optional metadata (default: ``load_metadata()``).

    Returns:
        :class:`PredictionResult`. Prices are in dollars and never negative.
    """
    model = model or load_model()
    meta = metadata or load_metadata()
    frame = _to_frame(records)
    column = get_config()["verdict"]["asking_column"]
    asking = None
    if column in frame.columns:  # used for the verdict, never as a model input
        asking = pd.to_numeric(frame[column].astype("string").str.replace(r"[$,]", "", regex=True)
                               .str.strip(), errors="coerce").to_numpy(dtype=float,
                                                                       na_value=np.nan)
        frame = frame.drop(columns=[column])
    clean, warnings = validate_input(frame, meta)
    tiny = int((clean["mileage"] < LOWEST_REAL_MILEAGE).sum())
    if tiny:
        warnings.append(f"'mileage': {tiny} value(s) under {LOWEST_REAL_MILEAGE} miles priced as "
                        f"{LOWEST_REAL_MILEAGE} miles")
    inputs = clean.assign(mileage=clean["mileage"].clip(lower=LOWEST_REAL_MILEAGE))
    price = np.clip(np.asarray(model.predict(inputs), dtype=float), 0, None)
    iv = meta.get("prediction_interval", {"low_ratio": 1.0, "high_ratio": 1.0})
    result = PredictionResult(price=price, low=price * iv["low_ratio"],
                              high=price * iv["high_ratio"], warnings=warnings,
                              clean_input=clean)
    compat = load_compatibility()
    if compat is not None:  # flag combinations of details never seen together
        result.issues = [compat.check(r) for r in clean.to_dict("records")]
        flagged = sum(map(bool, result.issues))
        if flagged:
            warnings.append(f"{flagged} car(s) have details that do not go together "
                            "(see 'consistency'); their estimates are less reliable")
    if asking is not None:
        result.asking = asking
        result.verdicts = [price_verdict(a, p) for a, p in zip(asking, price)]
    return result
