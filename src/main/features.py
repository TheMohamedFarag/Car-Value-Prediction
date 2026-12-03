"""Feature building and encoding shared by training, experiments and inference.

Two sklearn steps, so the whole chain is saved inside ``best_model.pkl``:

1. :class:`CarFeatureBuilder` - Member 3's leakage-safe ``CarPreprocessor``
   (cleaning, cross-column imputation, engineered features) plus the full model
   name, which later steps may target-encode or use as a category.
2. :class:`FeatureEncoder` - turns that frame into model-ready numbers
   (one-hot, ordinal codes, native pandas categories or CatBoost strings), with
   optional target encoding and linear-model interaction terms.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder

from src.conf.config import get_config, get_default
from src.utils.legacy import load_fe

CAT_COLS = ["make", "condition", "cylinders", "fuel", "title_status",
            "transmission", "drive", "type", "base_model"]
AGG_COLS = ["mileage_ratio_to_year_avg", "make_freq", "base_model_freq", "make_type_freq"]
HIGH_CARD_COLS = ["model_text", "make_model"]
TARGET_ENCODE_COLS = ["base_model", "model_text", "make_model"]
ENCODINGS = ("onehot_scaled", "onehot", "ordinal", "native", "catboost")


def categorical_columns(raw_model: bool) -> list[str]:
    """Categorical column names produced by :class:`FeatureEncoder`."""
    return CAT_COLS + (HIGH_CARD_COLS if raw_model else [])


class CarFeatureBuilder(BaseEstimator, TransformerMixin):
    """Member 3's ``CarPreprocessor`` plus the cleaned full model name."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CarFeatureBuilder":
        """Learn the train-only statistics used by ``CarPreprocessor``."""
        self.preprocessor_ = load_fe().CarPreprocessor(use_agg_features=True).fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return engineered features plus ``model_text``."""
        out = self.preprocessor_.transform(X)
        out["model_text"] = load_fe().basic_clean(X[["make", "model"]])["model"].to_numpy()
        return out


class FeatureEncoder(BaseEstimator, TransformerMixin):
    """Encode the builder's frame for a specific model family.

    Args:
        encoding: One of ``onehot_scaled`` (linear), ``onehot``, ``ordinal``,
            ``native`` (pandas categories) or ``catboost`` (strings).
        use_agg: Keep Member 3's train-fitted frequency / ratio features.
        target_encode: Add cross-fitted target encodings of the model names.
        raw_model: Keep the full model name as a categorical column.
        interactions: Add squared and age x mileage terms (for linear models).
    """

    def __init__(self, encoding: str = "native", use_agg: bool = True,
                 target_encode: bool = False, raw_model: bool = False,
                 interactions: bool = False):
        self.encoding = encoding
        self.use_agg = use_agg
        self.target_encode = target_encode
        self.raw_model = raw_model
        self.interactions = interactions

    # ------------------------------------------------------------ helpers
    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X if self.use_agg else X.drop(columns=AGG_COLS)
        df = df.copy()
        df["make_model"] = df["make"].astype(str) + " " + df["model_text"].astype(str)
        if self.interactions:
            df["car_age_sq"] = df["car_age"] ** 2
            df["log_mileage_sq"] = df["log_mileage"] ** 2
            df["age_x_log_mileage"] = df["car_age"] * df["log_mileage"]
        return df

    def _numeric(self, df: pd.DataFrame, te: np.ndarray | None) -> pd.DataFrame:
        num = df[self.num_cols_].astype("float32")
        if te is not None:
            for i, col in enumerate(TARGET_ENCODE_COLS):
                num[f"te_{col}"] = te[:, i].astype("float32")
        return num

    # ------------------------------------------------------------ fit / transform
    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEncoder":
        """Fit encoders (see :meth:`fit_transform`)."""
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> Any:
        """Fit on training rows; target encodings are cross-fitted to avoid leakage."""
        if self.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding: {self.encoding}")
        df = self._prepare(X)
        te = None
        if self.target_encode:
            if y is None:
                raise ValueError("target_encode=True needs y")
            self.target_encoder_ = TargetEncoder(target_type="continuous",
                                                 random_state=get_default("RANDOM_STATE"))
            te = self.target_encoder_.fit_transform(df[TARGET_ENCODE_COLS].astype(object), y)
        self.cat_cols_ = categorical_columns(self.raw_model)
        self.num_cols_ = [c for c in df.columns if c not in CAT_COLS + HIGH_CARD_COLS]
        num = self._numeric(df, te)
        cats = df[self.cat_cols_].astype(str)

        if self.encoding in ("onehot_scaled", "onehot"):
            self.imputer_ = SimpleImputer(strategy="median").fit(num)
            if self.encoding == "onehot_scaled":
                self.scaler_ = RobustScaler().fit(self.imputer_.transform(num))
                self.ohe_ = OneHotEncoder(
                    min_frequency=get_config()["features"]["onehot_min_frequency_linear"],
                    handle_unknown="infrequent_if_exist", sparse_output=True).fit(cats)
            else:
                self.ohe_ = OneHotEncoder(
                    min_frequency=get_config()["features"]["onehot_min_frequency_tree"],
                    handle_unknown="ignore", sparse_output=False, dtype=np.float32).fit(cats)
        else:
            self.levels_ = {c: np.sort(cats[c].unique()) for c in self.cat_cols_}
        return self._encode(num, cats)

    def transform(self, X: pd.DataFrame) -> Any:
        """Apply the fitted encoders to new rows."""
        df = self._prepare(X)
        te = (self.target_encoder_.transform(df[TARGET_ENCODE_COLS].astype(object))
              if self.target_encode else None)
        return self._encode(self._numeric(df, te), df[self.cat_cols_].astype(str))

    def _encode(self, num: pd.DataFrame, cats: pd.DataFrame) -> Any:
        if self.encoding == "onehot_scaled":
            scaled = self.scaler_.transform(self.imputer_.transform(num))
            return sparse.hstack([sparse.csr_matrix(scaled), self.ohe_.transform(cats)],
                                 format="csr")
        if self.encoding == "onehot":
            return np.hstack([self.imputer_.transform(num).astype(np.float32),
                              self.ohe_.transform(cats)])
        out = num.copy()
        for c in self.cat_cols_:
            if self.encoding == "catboost":
                out[c] = cats[c].astype(object)
                continue
            levels = self.levels_[c]
            known = cats[c].where(cats[c].isin(levels))
            if self.encoding == "native":
                out[c] = pd.Categorical(known, categories=levels)
            else:  # ordinal: unseen -> -1
                out[c] = pd.Categorical(known, categories=levels).codes.astype("float32")
        if self.encoding == "ordinal":
            out = out.fillna(-1.0)
        return out
