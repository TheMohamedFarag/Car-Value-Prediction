"""Turn the EPA fuel economy data into the compact reference the app reads.

Source: https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip (US Department of
Energy / EPA, public data, model years 1984 onwards).

Standard library only, so it can be run in isolated mode on the downloaded file::

    python -I src/main/vehicle_specs_build.py vehicles.csv.zip src/resources/vehicle_specs.json
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import zipfile

DRIVES = {"Front-Wheel Drive": "fwd", "Rear-Wheel Drive": "rwd", "2-Wheel Drive": "rwd",
          "All-Wheel Drive": "4wd", "4-Wheel Drive": "4wd", "4-Wheel or All-Wheel Drive": "4wd",
          "Part-time 4-Wheel Drive": "4wd"}
CLASSES = (("pickup", "pickup"), ("sport utility", "suv"), ("minivan", "minivan"),
           ("van", "van"), ("station wagon", "wagon"), ("two seater", "twoseat"),
           ("special purpose", "special"), ("cars", "car"))


def compact(text: str) -> str:
    """Lower-case letters and digits only (``Mercedes-Benz`` -> ``mercedesbenz``)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def fuel_of(row: dict[str, str]) -> str:
    """Map EPA fuel columns to the listing vocabulary."""
    kind, fuel = row.get("atvType", ""), row.get("fuelType1", "")
    if kind == "EV" or fuel == "Electricity":
        return "electric"
    if kind in ("Hybrid", "Plug-in Hybrid"):
        return "hybrid"
    if fuel == "Diesel":
        return "diesel"
    if fuel in ("Natural Gas", "Hydrogen"):
        return "other"
    return "gas"


def cylinders_of(row: dict[str, str], fuel: str) -> str:
    """``"N cylinders"``, ``"none"`` for electric cars, ``"other"`` otherwise."""
    if fuel == "electric":
        return "none"
    value = row.get("cylinders", "")
    if value.isdigit() and int(value) in (3, 4, 5, 6, 8, 10, 12):
        return f"{value} cylinders"
    return "other"


def class_of(vclass: str) -> str:
    """Broad body family of an EPA size class."""
    low = vclass.lower()
    return next((group for needle, group in CLASSES if needle in low), "special")


def year_spans(years: set[int]) -> str:
    """``{2010, 2011, 2012, 2015}`` -> ``"2010-2012,2015"``."""
    spans: list[list[int]] = []
    for year in sorted(years):
        if spans and year == spans[-1][1] + 1:
            spans[-1][1] = year
        else:
            spans.append([year, year])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def build(source: str) -> dict:
    """``{make: {model: {"class": group, "variants": {"drive|fuel|cyl|trans": years}}}}``."""
    with zipfile.ZipFile(source) as archive, archive.open("vehicles.csv") as handle:
        rows = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8", errors="replace")))
    found: dict = {}
    for row in rows:
        drive = DRIVES.get(row["drive"], "unknown")
        fuel = fuel_of(row)
        trans = ("manual" if row["trany"].startswith("Manual")
                 else "automatic" if row["trany"].startswith("Automatic") else "other")
        key = "|".join((drive, fuel, cylinders_of(row, fuel), trans))
        entry = found.setdefault(compact(row["make"]), {}).setdefault(
            row["model"], {"class": class_of(row["VClass"]), "variants": {}})
        entry["variants"].setdefault(key, set()).add(int(row["year"]))
    for models in found.values():
        for entry in models.values():
            entry["variants"] = {k: year_spans(v) for k, v in sorted(entry["variants"].items())}
    return found


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    specs = build(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as out:
        json.dump(specs, out, separators=(",", ":"), sort_keys=True)
    print(f"{len(specs)} makes, {sum(map(len, specs.values()))} models -> {sys.argv[2]}")
