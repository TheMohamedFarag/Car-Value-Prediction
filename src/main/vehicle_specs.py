"""What was actually built: drive, fuel, cylinders, gearbox and body per car.

Combines the EPA reference (``vehicle_specs.json``, see
``vehicle_specs_build.py``) with the hand-written rules in
``src/conf/vehicle_rules.json``. Listing text such as ``"camry le"`` or
``"3series 328i"`` is matched to a model family here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.conf.config import get_config, resolve_path
from src.utils.io import load_json
from src.utils.logger import get_logger

log = get_logger(__name__)

FIELDS = ("drive", "fuel", "cylinders", "transmission")
EVERY_YEAR = ((1900, 2100),)

Spans = tuple[tuple[int, int], ...]
Variant = tuple[str, str, str, str, Spans]  # drive, fuel, cylinders, transmission, years


def compact(text: Any) -> str:
    """Lower-case letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def parse_spans(text: str) -> Spans:
    """``"2010-2012,2015"`` -> ``((2010, 2012), (2015, 2015))``."""
    return tuple((int(p.split("-")[0]), int(p.split("-")[-1])) for p in text.split(","))


def name_forms(model: str) -> list[list[str]]:
    """Token lists of an EPA model name; ``"Caravan/Grand Caravan"`` gives both."""
    forms = []
    for part in str(model).lower().replace("-", "").replace(".", "").split("/"):
        tokens = [t for t in (compact(w) for w in part.split()) if t]
        while tokens and tokens[0] in ("new", "amg"):
            tokens = tokens[1:]
        if tokens:
            forms.append(tokens)
    return forms


def starts_with(tokens: list[str], family: str) -> bool:
    """Does a whole number of leading tokens spell ``family``?"""
    joined = ""
    for token in tokens:
        joined += token
        if joined == family:
            return True
    return False


@dataclass(frozen=True)
class Car:
    """What is known about one make and model."""

    family: str
    variants: tuple[Variant, ...]
    types: tuple[str, ...]      # body styles it was built with (empty = unknown)
    exact_types: bool           # True when hand-written, False when only the EPA size class
    only: tuple[tuple[str, str], ...] = ()  # (field, value) implied by the name, e.g. "tdi"
    sources: tuple[tuple[str, str], ...] = ()  # (make, EPA model name) matched
    type_years: tuple[tuple[str, Spans], ...] = ()  # bodies sold only in some years

    def types_in(self, year: int | None) -> list[str]:
        """Body styles sold in ``year`` (all of them if none or the year is unknown)."""
        limited = dict(self.type_years)
        out = [t for t in self.types if year is None or t not in limited
               or any(a <= year <= b for a, b in limited[t])]
        return out or list(self.types)

    def years(self) -> tuple[int, int] | None:
        """First and last model year in the reference, ``None`` if open-ended."""
        spans = [s for v in self.variants for s in v[4] if s != EVERY_YEAR[0]]
        if not spans or len(spans) < len([s for v in self.variants for s in v[4]]):
            return None
        return min(a for a, _ in spans), max(b for _, b in spans)

    def built(self, year: int | None) -> list[tuple[str, str, str, str]]:
        """Versions sold in ``year``; the nearest model year if there were none."""
        def gap(spans: Spans) -> int:
            return min(max(a - year, year - b, 0) for a, b in spans)

        rows = list(self.variants)
        if year is not None and rows:
            best = min(gap(v[4]) for v in rows)
            rows = [v for v in rows if gap(v[4]) == best]
        out = [v[:4] for v in rows]
        for field, value in self.only:
            i = FIELDS.index(field)
            out = [v for v in out if v[i] == value] or out
        return out


class VehicleSpecs:
    """Look up cars in the EPA reference and the hand-written rules."""

    def __init__(self, specs: dict[str, Any], rules: dict[str, Any]):
        self.rules = rules
        self.models: dict[str, list[tuple[list[list[str]], str, list[Variant], str]]] = {}
        for make, models in specs.items():
            self.models[make] = [
                (name_forms(name), entry["class"],
                 [(*key.split("|"), parse_spans(years)) for key, years in entry["variants"].items()],
                 name)
                for name, entry in models.items()]

    # ------------------------------------------------------------- matching
    def _tokens(self, make: str, model: str) -> list[str]:
        tokens = [t for t in (compact(w) for w in model.split()) if t]
        skip = self.rules["brand_words"].get(make, []) + ["new"]
        while len(tokens) > 1 and tokens[0] in skip:
            tokens = tokens[1:]
        return tokens

    def _candidates(self, make: str, tokens: list[str]) -> list[str]:
        """Family names to try, most specific first."""
        aliases = self.rules["aliases"].get(make, {})
        series = self.rules["series"].get(make, {})
        first, second = tokens[0], tokens[1] if len(tokens) > 1 else ""
        both = first + second
        out = []
        if second and (both in aliases or both in series or both in self.rules["compounds"]
                       or (len(first) <= 3 and first.isalpha() and re.search(r"\d", second))):
            out.append(both)
        if first in series and re.fullmatch(r"\d{3}[a-z]*", second):
            out.insert(0, second)
        out.append(first)
        return out

    def _search(self, make: str, family: str) -> list[tuple[str, list[Variant], str, str]]:
        """EPA entries of one family, leaving out longer families such as Bronco Sport."""
        pattern = self.rules["series"].get(make, {}).get(family)
        longer = [c for c in self.rules["compounds"] if c != family and c.startswith(family)]
        searches = [(make, family)]
        if make == "ram":  # sold as "Dodge Ram" before 2011
            searches.append(("dodge", "ram" + family))
        if make == "dodge" and family.startswith("ram") and len(family) > 3:
            searches.append(("ram", family[3:]))
        found = []
        for mk, name in searches:
            for forms, group, variants, epa_name in self.models.get(mk, []):
                for tokens in forms:
                    if pattern:
                        heads = (tokens[0], "".join(tokens[:2]))
                        hit = any(re.fullmatch(pattern, h) for h in heads)
                    else:
                        hit = starts_with(tokens, name) and not any(
                            starts_with(tokens, c) for c in longer)
                    if hit:
                        found.append((group, variants, mk, epa_name))
                        break
        return found

    def _keyword_values(self, tokens: list[str], field: str) -> list[str]:
        table = self.rules["keywords"][field]
        def named(token: str, word: str) -> bool:  # "xdrive28i" counts as "xdrive"
            return token == word or (len(word) >= 5 and token.startswith(word))

        return [value for value, words in table.items()
                if any(named(t, w) for t in tokens[1:] for w in words)]

    @staticmethod
    def _style(text: str) -> tuple[list[str], tuple[tuple[str, Spans], ...]]:
        """``"sedan coupe:1994-1996"`` -> body names and the years of limited ones."""
        names, years = [], []
        for token in text.split():
            name, _, spans = token.partition(":")
            names.append(name)
            if spans:
                years.append((name, parse_spans(spans)))
        return names, tuple(years)

    def _manual(self, make: str, model: str) -> tuple[list[Variant], list[str]] | None:
        """Hand-written versions for trucks and vans the EPA data does not cover."""
        def spans(item: list[str]) -> Spans:
            return parse_spans(item[-1]) if item[-1][:1] in "12" and "-" in item[-1] else EVERY_YEAR

        for rule in self.rules["manual"]:
            if rule["make"] != make or not re.fullmatch(rule["match"], model):
                continue
            variants = []
            for drive in (d if isinstance(d, list) else [d] for d in rule["drive"]):
                for engine in rule["engines"]:
                    for gearbox in rule["transmission"]:
                        years = EVERY_YEAR
                        for part in (spans(drive), spans(engine), spans(gearbox)):
                            years = tuple((max(a, c), min(b, d)) for a, b in years
                                          for c, d in part if max(a, c) <= min(b, d))
                        if years:
                            variants.append((drive[0], engine[0], engine[1], gearbox[0], years))
            return variants, rule["types"]
        return None

    @lru_cache(maxsize=8192)
    def car(self, make: str, model: str) -> Car | None:
        """Facts about a make and model key, or ``None`` if the family is unknown."""
        mk = compact(make)
        text = re.sub(r"\s+", " ", str(model).strip().lower())
        tokens = self._tokens(mk, text)
        if not tokens or text in ("unknown", "other"):
            return None
        if len(tokens) > 1 and tokens[0] in self.rules["sub_brands"].get(mk, []):
            mk, tokens = tokens[0], tokens[1:]  # "toyota scion xb" is a Scion
        only = tuple((f, v) for f in ("drive", "fuel") for v in self._keyword_values(tokens, f))
        named_types = self._keyword_values(tokens, "type")
        styles = self.rules["body_styles"].get(mk, {})

        manual = self._manual(mk, text)
        if manual:
            return Car(tokens[0], tuple(manual[0]), tuple(manual[1]), True, only)

        aliases = self.rules["aliases"].get(mk, {})
        candidates = self._candidates(mk, tokens)
        for candidate in candidates:
            names = aliases.get(candidate, [candidate])
            found = [hit for name in names for hit in self._search(mk, name)]
            keys = ["".join(tokens[:2]), candidate, *names, tokens[0]]
            keys += [name for name, pattern in self.rules["series"].get(mk, {}).items()
                     if re.fullmatch(pattern, candidate)]
            if mk in self.rules["letter_models"]:  # "rx350" is an RX
                keys.append(re.sub(r"\d+[a-z]*$", "", tokens[0]))
            style = next((styles[k] for k in keys if k in styles), None)
            if not found and (style is None or candidate != candidates[-1]):
                continue  # a shorter name may still have engine data
            variants = tuple(dict.fromkeys(v for _, vs, _, _ in found for v in vs))
            exact = style is not None
            types, type_years = self._style(style or "")
            if not exact:
                groups = {group for group, _, _, _ in found}
                allowed = self.rules["class_types"]
                if groups and not groups - set(allowed):
                    types = list(dict.fromkeys(t for g in sorted(groups) for t in allowed[g]))
            if set(named_types) & set(types):
                types = [t for t in types if t in named_types]
            return Car(names[0], variants, tuple(types), exact, only,
                       tuple(dict.fromkeys((mk_, name) for _, _, mk_, name in found)),
                       type_years)
        return None

    def front_drive_pickup(self, model: str) -> bool:
        """Is this one of the few pickups sold with front-wheel drive?"""
        return compact(model).startswith(tuple(self.rules["front_drive_pickups"]))

    def listable(self, make: str, model: str) -> bool:
        """Should this listing name be offered in the model dropdown?

        Left out: names the reference cannot identify, and leftovers of cut-off
        listing titles ("2012", "altima 2", "benz ml350"). They can still be typed
        under "Other".
        """
        mk = compact(make)
        tokens = model.split()
        if model in self.rules["hidden_models"].get(mk, []) or not tokens:
            return False
        if mk == "mercedesbenz" and tokens[0] == "benz":
            return False  # "benz ml350" duplicates "ml350"
        if re.fullmatch(r"(19|20)\d\d", tokens[0]):
            return False
        if model not in self.rules["numbered_names"] and any(
                re.fullmatch(r"\d", t) for t in tokens[1:]):
            return False  # "altima 2" is a cut-off "altima 2.5"
        car = self.car(make, model)
        return car is not None and bool(car.variants or car.exact_types)

    @lru_cache(maxsize=256)
    def make_values(self, make: str, field: str) -> frozenset[str]:
        """Every value of ``field`` the brand has built (guard for unmatched models)."""
        i = FIELDS.index(field)
        return frozenset(v[i] for _, _, vs, _ in self.models.get(compact(make), []) for v in vs)


@lru_cache(maxsize=1)
def load_vehicle_specs() -> VehicleSpecs | None:
    """Load the reference and rules, or ``None`` if the reference is missing."""
    cfg = get_config()
    path = resolve_path("vehicle_specs", cfg)
    if not path.exists():
        log.warning("%s missing; dropdowns fall back to the listings only", path)
        return None
    return VehicleSpecs(load_json(path), load_json(resolve_path("vehicle_rules", cfg)))
