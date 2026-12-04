"""Check every car in the Price check lists against independent sources.

Sources:
  * EPA fuel economy file (``vehicles.csv.zip``): body-size columns, class and names
  * NHTSA vPIC model lists saved as ``<make>__<car|truck|mpv>.json``
  * the project rules (``src/conf/vehicle_rules.json``)

Run in isolated mode, passing the downloaded files as arguments::

    python -I experiments/research_cars.py vehicles.csv.zip nhtsa_folder

Writes ``reports/car_list_audit.csv`` (one row per offered make and model).
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.main.compatibility import LAST, load_compatibility  # noqa: E402
from src.main.vehicle_specs import compact, name_forms, starts_with  # noqa: E402

BROAD = {"sedan": "car", "coupe": "car", "convertible": "car", "hatchback": "car", "wagon": "car",
         "pickup": "truck", "truck": "truck", "van": "truck", "bus": "truck",
         "suv": "mpv", "offroad": "mpv", "mini-van": "mpv"}


def epa_bodies(rows: list[dict]) -> tuple[set[str], int, int]:
    """Body styles the EPA rows prove exist, plus first and last model year."""
    found: set[str] = set()
    for r in rows:
        name, vclass = r["model"].lower(), r["VClass"].lower()
        def has(*columns: str) -> bool:
            return any(float(r.get(c) or 0) > 0 for c in columns)
        if "pickup" in vclass:
            found.add("pickup")
        elif "sport utility" in vclass:
            found.add("suv")
        elif "minivan" in vclass:
            found.add("mini-van")
        elif "van" in vclass:
            found.add("van")
        else:
            if "station wagon" in vclass or re.search(r"wagon|avant|touring wagon", name):
                found.add("wagon")
            if re.search(r"convertible|cabriolet|cabrio|roadster|spyder|spider", name):
                found.add("convertible")
            if has("hpv", "hlv"):
                found.add("hatchback")
            if has("pv4", "lv4"):
                found.add("4-door")
            if has("pv2", "lv2"):
                found.add("2-door")
    years = [int(r["year"]) for r in rows]
    return found, min(years, default=0), max(years, default=0)


def disagreements(mine: set[str], epa: set[str]) -> list[str]:
    """Bodies EPA shows that the rules do not offer."""
    missing = [b for b in ("pickup", "suv", "mini-van", "van", "wagon", "convertible", "hatchback")
               if b in epa and b not in mine]
    if "suv" in missing and "wagon" in mine:
        missing.remove("suv")  # crossovers are classed either way
    if "wagon" in missing and mine & {"suv", "hatchback", "mini-van"}:
        missing.remove("wagon")  # EPA calls many hatchbacks and small SUVs station wagons
    if "4-door" in epa and not mine & {"sedan", "hatchback", "wagon", "suv", "pickup"}:
        missing.append("4-door sedan")
    if "2-door" in epa and not mine & {"coupe", "convertible", "hatchback"}:
        missing.append("2-door coupe")
    return missing


def nhtsa_types(folder: Path) -> dict[str, dict[str, set[str]]]:
    """``{make: {model name: {"car", "truck", "mpv"}}}`` from the saved responses."""
    out: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for path in folder.glob("*__*.json"):
        make, kind = path.stem.split("__")
        for item in json.loads(path.read_text(encoding="utf-8")).get("Results", []):
            out[compact(make)][item["Model_Name"]].add(kind)
    return out


def main(epa_zip: str, nhtsa_folder: str) -> None:
    """Audit every offered make and model."""
    compat = load_compatibility()
    specs = compat.specs
    raw: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with zipfile.ZipFile(epa_zip).open("vehicles.csv") as handle:
        for r in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8", errors="replace")):
            raw[(compact(r["make"]), r["model"])].append(r)
    nhtsa = nhtsa_types(Path(nhtsa_folder))
    out = []
    for make in compat.makes():
        for model in compat.models(make):
            if model in LAST:
                continue
            info = compat.meta["makes"][make]["models"][model]
            car = specs.car(make, model)
            lo, hi = compat.year_range(make, model)
            mine = {t for year in range(lo, hi + 1)  # what the page really offers
                    for t in compat.options(make, model, {}, "type", year) if t not in LAST}
            rows = [r for key in (car.sources if car else ())
                    for r in raw.get((key[0], key[1]), [])]
            rows_in_range = [r for r in rows if lo - 1 <= int(r["year"]) <= hi + 1]
            epa, _, _ = epa_bodies(rows_in_range)
            _, first, last = epa_bodies(rows)
            family = car.family if car else ""
            kinds: set[str] = set()
            for name, found in nhtsa.get(compact(make), {}).items():
                pattern = specs.rules["series"].get(compact(make), {}).get(family)
                for tokens in name_forms(name):
                    hit = (re.fullmatch(pattern, tokens[0]) if pattern
                           else family and (starts_with(tokens, family) or compact(name) == family))
                    if hit:
                        kinds |= found
            broad = {BROAD[t] for t in mine if t in BROAD}
            flags = []
            if not car or not (car.variants or car.exact_types):
                flags.append("not in reference")
            if mine and epa:
                missing = disagreements(mine, epa)
                if missing:
                    flags.append("EPA also shows " + "/".join(missing))
            if broad and kinds and not broad & kinds:
                flags.append(f"NHTSA says {'/'.join(sorted(kinds))}")
            out.append({"make": make, "model": model, "listings": info["n"], "family": family,
                        "offered_types": " ".join(sorted(mine)), "epa_bodies": " ".join(sorted(epa)),
                        "nhtsa_types": " ".join(sorted(kinds)),
                        "reference_years": f"{first}-{last}" if rows else "",
                        "listed_years": f"{lo}-{hi}",
                        "body_rule": "hand-written" if car and car.exact_types else
                                     ("EPA size class" if car and car.types else "listings"),
                        "flags": "; ".join(flags)})
    frame = pd.DataFrame(out)
    (ROOT / "reports").mkdir(exist_ok=True)
    frame.to_csv(ROOT / "reports" / "car_list_audit.csv", index=False)
    total = frame.listings.sum()
    print(f"{len(frame)} models | NHTSA lists the family for {(frame.nhtsa_types != '').mean():.0%} "
          f"({frame.listings[frame.nhtsa_types != ''].sum() / total:.0%} of listings)")
    flagged = frame[frame["flags"] != ""]
    print(f"flagged models: {len(flagged)} ({flagged.listings.sum() / total:.1%} of listings)")
    for kind in ("not in reference", "EPA also shows", "NHTSA says"):
        part = flagged[flagged["flags"].str.contains(kind)]
        print(f"\n== {kind}: {len(part)} models")
        fam = (part.groupby(["make", "family" if kind != "not in reference" else "model"])
               .agg(listings=("listings", "sum"), offered=("offered_types", "first"),
                    note=("flags", "first")).sort_values("listings", ascending=False))
        print(f"   {len(fam)} families; most listed:")
        for (mk, name), row in fam.head(60 if kind != "not in reference" else 40).iterrows():
            print(f"   {mk} {name} ({row.listings}) offers [{row.offered}] -> {row.note}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
