"""Which car details go together.

What a model was actually built with comes from the EPA fuel economy data and
hand-written rules (``vehicle_specs.py``), by model year: sellers' listings
contain mistakes such as a front-wheel-drive F-150. The training listings put
those values in order of popularity, and decide alone for cars the reference
does not know. There a value is possible when it appears in at least
``min_share`` of that car's listings (and at least ``min_count`` times), and has
been seen at least ``min_joint`` times together with the details chosen before
it, in this order::

    make -> model -> year range -> body type -> fuel -> cylinders -> drive -> transmission

Cars with few listings fall back to the whole make. Two physical rules are
always applied: electric cars have no cylinders, and non-electric cars cannot
have "none".

Build the tables:  ``python -m src.main.compatibility``  (also run by training).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.conf.config import get_config, resolve_path
from src.main.labels import make_name, model_name, value_name
from src.main.text_normalize import normalize_make, normalize_model
from src.main.vehicle_specs import FIELDS, Car, VehicleSpecs, compact, load_vehicle_specs
from src.utils.io import load_json, save_json
from src.utils.legacy import load_fe
from src.utils.logger import get_logger

log = get_logger(__name__)

CASCADE = ["type", "fuel", "cylinders", "drive", "transmission"]
UNKNOWN = "unknown"
LAST = ("other", UNKNOWN)  # always allowed: they say nothing specific about the car
TITLES = {"type": "Body type", "fuel": "Fuel", "cylinders": "Cylinders", "drive": "Drive",
          "transmission": "Transmission"}


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """The same text cleaning the model applies (``CarPreprocessor.basic_clean``)."""
    return load_fe().basic_clean(frame)


# --------------------------------------------------------------------- building
def build_compatibility(X: pd.DataFrame, config: dict[str, Any] | None = None
                        ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Count every observed combination of details per make and model.

    Args:
        X: Training features (raw, as stored in the split).
        config: Optional pre-loaded config.

    Returns:
        ``(table, meta)``: combination counts, and labels / year ranges per car.
    """
    rules = (config or get_config())["compatibility"]
    raw = X[["make", "model"]].astype(str).apply(lambda s: s.str.strip().str.lower())
    clean = _clean(X[["make", "model", "year"] + CASCADE])
    table = (clean.groupby(["make", "model"] + CASCADE, observed=True).size()
             .rename("n").reset_index())

    lo_q, hi_q = rules["year_quantiles"]

    def years(series: pd.Series) -> list[int]:
        return [int(np.floor(series.quantile(lo_q))), int(np.ceil(series.quantile(hi_q)))]

    labels = pd.DataFrame({"make": clean["make"], "model": clean["model"],
                           "raw_make": raw["make"], "raw_model": raw["model"]})
    meta: dict[str, Any] = {"makes": {}}
    for make, grp in clean.groupby("make"):
        lab = labels[labels["make"] == make]
        models = {}
        for model, mg in grp.groupby("model"):
            if model in LAST:
                continue
            raw_name = lab.loc[lab["model"] == model, "raw_model"].mode().iat[0]
            models[model] = {"label": raw_name, "n": int(len(mg)), "years": years(mg["year"])}
        meta["makes"][make] = {"label": lab["raw_make"].mode().iat[0], "n": int(len(grp)),
                               "years": years(grp["year"]), "models": models}
    meta["years"] = years(clean["year"])
    return table, meta


def save_compatibility(X: pd.DataFrame, config: dict[str, Any] | None = None) -> None:
    """Write the combination table and its metadata next to the model."""
    cfg = config or get_config()
    table, meta = build_compatibility(X, cfg)
    path = resolve_path("compatibility_table", cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    save_json(meta, resolve_path("compatibility_meta", cfg))
    log.info("Saved %s (%d combinations)", path, len(table))
    load_compatibility.cache_clear()


# --------------------------------------------------------------------- querying
class Compatibility:
    """Answer "which values are possible?" and "is this car consistent?"."""

    def __init__(self, table: pd.DataFrame, meta: dict[str, Any],
                 config: dict[str, Any] | None = None,
                 specs: VehicleSpecs | None = None):
        self.specs = specs
        self.rules = (config or get_config())["compatibility"]
        self.meta = meta
        self.table = table.astype({c: str for c in ["make", "model"] + CASCADE})
        cols = CASCADE + ["n"]
        self._by_model = {k: list(g[cols].itertuples(index=False, name=None))
                          for k, g in self.table.groupby(["make", "model"])}
        self._by_make = {k: list(g[cols].itertuples(index=False, name=None))
                         for k, g in self.table.groupby("make")}
        self._all = list(self.table[cols].itertuples(index=False, name=None))
        self._model_owner: dict[str, list[str]] = {}
        for make, info in meta["makes"].items():
            for model in info["models"]:
                self._model_owner.setdefault(model, []).append(make)

    # ---------------------------------------------------------------- keys
    @staticmethod
    def keys(make: Any, model: Any) -> tuple[str, str]:
        """Normalise user text to the keys used in the table."""
        mk = normalize_make(make if make is not None else UNKNOWN)
        md = normalize_model(mk, model if model is not None else UNKNOWN)
        row = _clean(pd.DataFrame([{"make": mk, "model": md}]))
        return str(row.at[0, "make"]), str(row.at[0, "model"])

    def makes(self) -> list[str]:
        """Make keys, sorted by their display label."""
        hidden = self.specs.rules["hidden_makes"] if self.specs else []
        return sorted((m for m in self.meta["makes"] if m != UNKNOWN
                       and compact(m) not in hidden and self.models(m)),
                      key=lambda m: self.meta["makes"][m]["label"])

    def label(self, make: str, model: str | None = None) -> str:
        """Display name of a make or model key."""
        info = self.meta["makes"].get(make, {})
        if model is None:
            return info.get("label", make)
        return info.get("models", {}).get(model, {}).get("label", model)

    def models(self, make: str) -> list[str]:
        """Model keys of a make, most listed first."""
        floor = self.rules["min_model_choice"]
        models = self.meta["makes"].get(make, {}).get("models", {})
        return [m for m, info in sorted(models.items(), key=lambda kv: -kv[1]["n"])
                if info["n"] >= floor and (self.specs is None or self.specs.listable(make, m))]

    def owners(self, model: str) -> list[str]:
        """Makes that have a model with this key."""
        return self._model_owner.get(model, [])

    def year_range(self, make: str, model: str) -> tuple[int, int]:
        """Plausible model years for the car (or the make, or all cars)."""
        info = self.meta["makes"].get(make)
        if info and model in info["models"] and model not in LAST and \
                info["models"][model]["n"] >= self.rules["min_model_listings"]:
            lo, hi = info["models"][model]["years"]
        elif info:
            lo, hi = info["years"]
        else:
            lo, hi = self.meta["years"]
        valid_lo, valid_hi = get_config()["data"]["valid_ranges"]["year"]
        lo, hi = max(int(lo), valid_lo), min(int(hi), valid_hi)
        car = self.specs.car(make, model) if self.specs and model not in LAST else None
        built = car.years() if car else None
        if built:  # keep the slider inside the years the model was built
            first, last = built
            # the reference starts in 1984, so earlier cars cannot be ruled out
            new_lo = max(lo, first - 1) if first > 1985 else lo
            new_hi = min(hi, last + 1)
            if new_lo <= new_hi:
                lo, hi = new_lo, new_hi
        return lo, hi

    # ---------------------------------------------------------------- options
    def _evidence(self, make: str, model: str) -> list[list[tuple]]:
        """Combination rows to learn from, most specific first."""
        out = []
        rows = None if model in LAST else self._by_model.get((make, model))
        if rows and sum(r[-1] for r in rows) >= self.rules["min_model_listings"]:
            out.append(rows)
        if make in self._by_make:
            out.append(self._by_make[make])
        out.append(self._all)
        return out

    def _allowed(self, rows: list[tuple], chosen: Mapping[str, str], field: str) -> list[str]:
        """Common enough for this car AND seen together with the details already chosen."""
        i = CASCADE.index(field)
        marginal: dict[str, int] = {}
        joint: dict[str, int] = {}
        prior = [(j, chosen.get(f, UNKNOWN)) for j, f in enumerate(CASCADE[:i])]
        prior = [(j, v) for j, v in prior if v not in LAST]
        for row in rows:
            value, n = row[i], row[-1]
            if value in LAST:
                continue
            marginal[value] = marginal.get(value, 0) + n
            if all(row[j] == v for j, v in prior):
                joint[value] = joint.get(value, 0) + n
        total = sum(marginal.values())
        if total < self.rules["min_count"]:
            return []
        common = [v for v, n in sorted(marginal.items(), key=lambda kv: -kv[1])
                  if n >= self.rules["min_count"] and n >= self.rules["min_share"] * total]
        if sum(joint.values()) < self.rules["min_count"]:  # too little joint evidence
            return common
        return [v for v in common if joint.get(v, 0) >= self.rules["min_joint"]]

    def _listed(self, make: str, model: str, chosen: Mapping[str, str], field: str) -> list[str]:
        """Values the listings support, from the model, the make or all cars."""
        for rows in self._evidence(make, model):
            values = self._allowed(rows, chosen, field)
            if values:
                return values
        return []

    def _popularity(self, make: str, model: str, field: str, values: list[str]) -> list[str]:
        """Order values by how often this car (then this make) is listed with them."""
        i = CASCADE.index(field)
        counts: list[dict[str, int]] = [{}, {}]
        for count, rows in zip(counts, (self._by_model.get((make, model), []),
                                        self._by_make.get(make, []))):
            for row in rows:
                count[row[i]] = count.get(row[i], 0) + row[-1]
        return sorted(values, key=lambda v: (-counts[0].get(v, 0), -counts[1].get(v, 0), v))

    @staticmethod
    def _built(car: Car, chosen: Mapping[str, str], field: str, year: int | None) -> list[str]:
        """Values on versions that match the engine and drive already chosen."""
        rows = car.built(year)
        for prior in CASCADE[:CASCADE.index(field)]:
            value = chosen.get(prior, UNKNOWN)
            if prior in FIELDS and value not in LAST:
                rows = [r for r in rows if r[FIELDS.index(prior)] == value] or rows
        i = FIELDS.index(field)
        return list(dict.fromkeys(r[i] for r in rows if r[i] not in LAST))

    def options(self, make: str, model: str, chosen: Mapping[str, str], field: str,
                year: int | None = None) -> list[str]:
        """Possible values of ``field``, most common first, ``unknown`` last.

        Args:
            make: Make key.
            model: Model key.
            chosen: Values already picked for the fields before ``field``.
            field: One of :data:`CASCADE`.
            year: Model year, if known.

        Returns:
            Allowed values; always ends with ``"other"`` and ``"unknown"``.
        """
        car = self.specs.car(make, model) if self.specs and model not in LAST else None
        values: list[str] = []
        if field == "type":
            values = self._listed(make, model, chosen, field)
            if car and car.exact_types:
                values = self._popularity(make, model, field, car.types_in(year))
            elif car and car.types:
                values = [v for v in values if v in car.types] or list(car.types)
        else:
            if car and car.variants:
                built = self._built(car, chosen, field, year)
                values = self._popularity(make, model, field, built)
            if not values:
                values = self._listed(make, model, chosen, field)
                if self.specs and (brand := self.specs.make_values(make, field)):
                    values = [v for v in values if v in brand]
        if field == "drive" and chosen.get("type") in ("pickup", "truck") and self.specs \
                and not self.specs.front_drive_pickup(model):
            values = [v for v in values if v != "fwd"] or ["4wd", "rwd"]
        fuel = chosen.get("fuel", UNKNOWN)
        if field == "cylinders" and fuel != UNKNOWN:  # physical rule, also when data is thin
            electric = fuel == "electric"
            values = [v for v in values if (v == "none") == electric]
            if electric and "none" not in values:
                values.insert(0, "none")
        return values + list(LAST)

    # ---------------------------------------------------------------- checking
    def check(self, record: Mapping[str, Any]) -> list[str]:
        """Plain-language problems with a car's details (empty list = consistent)."""
        fields = ("make", "model", "year", *CASCADE)
        return list(self._check(tuple(str(record.get(f, "")) for f in fields)))

    @lru_cache(maxsize=20000)
    def _check(self, values: tuple[str, ...]) -> tuple[str, ...]:
        record = dict(zip(("make", "model", "year", *CASCADE), values))
        record["year"] = pd.to_numeric(record["year"], errors="coerce")
        issues: list[str] = []
        make, model = self.keys(record.get("make"), record.get("model"))
        if make != UNKNOWN and make not in self.meta["makes"]:
            issues.append(f"Make '{make}' is not in the data")
            return tuple(issues)
        name = f"{make_name(self.label(make))} {model_name(self.label(make), self.label(make, model))}"
        known = model in self.meta["makes"].get(make, {}).get("models", {})
        if model not in LAST and not known and self.owners(model):
            makers = ", ".join(make_name(self.label(m)) for m in self.owners(model)[:3])
            issues.append(f"The model '{model}' is sold by {makers}, not by {make_name(self.label(make))}")
        year = record.get("year")
        if year is not None and not pd.isna(year):
            lo, hi = self.year_range(make, model)
            tol = self.rules["year_tolerance"]
            if not lo - tol <= int(year) <= hi + tol:
                issues.append(f"Year {int(year)} is outside the years for {name} ({lo}-{hi})")
        chosen: dict[str, str] = {}
        built = None if year is None or pd.isna(year) else int(year)
        for field in CASCADE:
            value = str(record.get(field, UNKNOWN) or UNKNOWN).strip().lower()
            allowed = self.options(make, model, chosen, field, built)
            if value not in allowed:
                context = ", ".join(value_name(f, chosen[f]) for f in chosen if chosen[f] != UNKNOWN)
                when = f"{built} " if built else ""
                options = ", ".join(value_name(field, v) for v in allowed[:6])
                issues.append(f"{TITLES[field]} '{value_name(field, value)}' does not occur for "
                              f"{when}{name}" + (f" ({context})" if context else "")
                              + f". Possible: {options}")
                value = UNKNOWN  # judge later fields without the bad value
            chosen[field] = value
        return tuple(issues)


@lru_cache(maxsize=1)
def load_compatibility() -> Compatibility | None:
    """Load the saved tables, or ``None`` if they have not been built."""
    table, meta = resolve_path("compatibility_table"), resolve_path("compatibility_meta")
    if not (table.exists() and meta.exists()):
        log.warning("Compatibility tables missing; run python -m src.main.compatibility")
        return None
    return Compatibility(pd.read_csv(table, dtype=str).astype({"n": int}), load_json(meta),
                         specs=load_vehicle_specs())


if __name__ == "__main__":
    from src.utils.io import load_split

    save_compatibility(load_split()["X_train"])
