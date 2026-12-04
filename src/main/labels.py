"""Readable names for the lower-case keys the data and the model use.

Only what is shown on screen changes: the stored values passed to the model and
the API stay exactly as they are.
"""
from __future__ import annotations

import re
from typing import Any

MAKES = {"bmw": "BMW", "gmc": "GMC", "fiat": "FIAT", "mercedes-benz": "Mercedes-Benz",
         "land rover": "Land Rover", "land_rover": "Land Rover", "alfa-romeo": "Alfa Romeo",
         "alfa romeo": "Alfa Romeo", "aston-martin": "Aston Martin", "aston martin": "Aston Martin",
         "mini": "MINI", "ram": "Ram"}

VALUES = {
    "drive": {"fwd": "Front-wheel (FWD)", "rwd": "Rear-wheel (RWD)", "4wd": "4WD / AWD"},
    "type": {"sedan": "Sedan", "suv": "SUV", "pickup": "Pickup", "truck": "Truck",
             "coupe": "Coupe", "hatchback": "Hatchback", "van": "Van", "mini-van": "Minivan",
             "convertible": "Convertible", "wagon": "Wagon", "offroad": "Off-road", "bus": "Bus"},
    "fuel": {"gas": "Gasoline", "diesel": "Diesel", "hybrid": "Hybrid", "electric": "Electric"},
    "cylinders": {"none": "None (electric)"},
    "title_status": {"clean": "Clean", "rebuilt": "Rebuilt", "salvage": "Salvage",
                     "lien": "Lien (loan still owed)", "missing": "Missing"},
}
SHARED = {"unknown": "Not sure", "other": "Other"}

# whole listing names that need more than capital letters
PHRASES = {
    "town and": "Town & Country", "town country": "Town & Country", "romeo giulia": "Giulia",
    "romeo stelvio": "Stelvio", "romeo tonale": "Tonale", "martin vantage": "Vantage",
    "martin dbx": "DBX", "portofino full": "Portofino", "g wagon": "G-Wagon", "id 4": "ID.4", "tc by": "TC by Maserati",
    "f150 supercrew": "F-150 SuperCrew", "f250 super": "F-250 Super Duty",
    "f350 super": "F-350 Super Duty", "f450 super": "F-450 Super Duty",
    "f550 super": "F-550 Super Duty", "super duty": "Super Duty",
    "tacoma double": "Tacoma Double Cab", "tundra double": "Tundra Double Cab",
    "frontier king": "Frontier King Cab", "frontier crew": "Frontier Crew Cab",
    "titan crew": "Titan Crew Cab", "titan king": "Titan King Cab",
    "colorado work": "Colorado Work Truck", "canyon crew": "Canyon Crew Cab",
    "1500 big": "1500 Big Horn", "2500 big": "2500 Big Horn", "3500 big": "3500 Big Horn",
    "2500 mega": "2500 Mega Cab", "1500 quad": "1500 Quad Cab", "2500 quad": "2500 Quad Cab",
    "3500 quad": "3500 Quad Cab", "1500 crew": "1500 Crew Cab", "2500 crew": "2500 Crew Cab",
    "3500 crew": "3500 Crew Cab", "1500 regular": "1500 Regular Cab",
    "mdx shawd": "MDX SH-AWD", "rdx shawd": "RDX SH-AWD", "tl shawd": "TL SH-AWD",
    "tlx shawd": "TLX SH-AWD", "mdx sh": "MDX SH-AWD", "rdx sh": "RDX SH-AWD",
}
LAND_ROVER = {"sport": "Range Rover Sport", "range sport": "Range Rover Sport",
              "evoque": "Range Rover Evoque", "range evoque": "Range Rover Evoque",
              "velar": "Range Rover Velar", "range velar": "Range Rover Velar",
              "hse": "Range Rover HSE", "range": "Range Rover",
              "supercharged": "Range Rover Supercharged",
              "autobiography": "Range Rover Autobiography", "sport hse": "Range Rover Sport HSE",
              "range hse": "Range Rover HSE", "range se": "Range Rover SE",
              "sport se": "Range Rover Sport SE", "sport supercharged": "Range Rover Sport Supercharged",
              "sport svr": "Range Rover Sport SVR", "sport hst": "Range Rover Sport HST"}

WORDS = {"f150": "F-150", "f250": "F-250", "f350": "F-350", "f450": "F-450", "f550": "F-550",
         "f650": "F-650", "f750": "F-750", "e150": "E-150", "e250": "E-250", "e350": "E-350",
         "e450": "E-450", "crv": "CR-V", "hrv": "HR-V", "crz": "CR-Z", "chr": "C-HR", "brz": "BRZ",
         "rav4": "RAV4", "4runner": "4Runner", "fj": "FJ", "fpace": "F-Pace", "ftype": "F-Type",
         "epace": "E-Pace", "stype": "S-Type", "xtype": "X-Type", "supercrew": "SuperCrew",
         "4matic": "4MATIC", "4motion": "4Motion", "4x4": "4x4", "4xe": "4xe", "mache": "Mach-E",
         "shawd": "SH-AWD", "promaster": "ProMaster", "lesabre": "LeSabre", "lacrosse": "LaCrosse",
         "mazdaspeed3": "Mazdaspeed3", "etron": "e-tron", "ehybrid": "E-Hybrid", "evoque": "Evoque",
         "mazda3": "Mazda3", "mazda5": "Mazda5", "mazda6": "Mazda6"}
# short trim codes that contain a vowel, so the "no vowel" rule would miss them
ACRONYMS = {"se", "le", "ex", "exl", "ls", "es", "is", "sel", "ses", "xse", "xle", "gle", "gla",
            "glc", "amg", "sti", "gti", "gli", "tdi", "tsi", "gto", "srt", "ats", "esv", "ev",
            "ux", "eos", "ilx", "tsx", "si", "xe", "ie", "ce", "sle", "awd",
            "slk", "slc", "usa", "suv", "ute"}


def _word(token: str) -> str:
    if token in WORDS:
        return WORDS[token]
    if match := re.fullmatch(r"(\d)series", token):
        return f"{match[1]} Series"
    if match := re.fullmatch(r"([a-z]{1,3})class", token):
        return f"{match[1].upper()}-Class"
    if match := re.fullmatch(r"cx(\d+)", token):
        return f"CX-{match[1]}"
    if match := re.fullmatch(r"mx(\d+)", token):
        return f"MX-{match[1]}"
    if token.startswith("xdrive"):
        return "xDrive" + token[6:]
    if re.fullmatch(r"\d{3}(i|ci|xi|d|is)", token):  # BMW engine names keep small letters
        return token
    if re.search(r"\d", token):
        return token.upper()
    if token in ACRONYMS or (len(token) <= 3 and not re.search(r"[aeiouy]", token)):
        return token.upper()
    return token.capitalize()


def make_name(raw: Any) -> str:
    """``"mercedes-benz"`` -> ``"Mercedes-Benz"``."""
    key = str(raw).strip().lower()
    return MAKES.get(key, SHARED.get(key, key.replace("_", " ").title()))


def model_name(make: Any, raw: Any) -> str:
    """``("ford", "f150 xlt")`` -> ``"F-150 XLT"``."""
    make_key, key = str(make).strip().lower(), str(raw).strip().lower()
    if key in SHARED:
        return SHARED[key]
    if make_key == "mazda" and key in ("2", "3", "5", "6"):
        return f"Mazda{key}"
    if make_key in ("land_rover", "land rover") and key in LAND_ROVER:
        return LAND_ROVER[key]
    if key in PHRASES:
        return PHRASES[key]
    return " ".join(_word(t) for t in key.split())


def model_names(make: Any, raws: list[str]) -> dict[str, str]:
    """Names for a model list; identical ones also show how they were listed."""
    names = {raw: model_name(make, raw) for raw in raws}
    shown = list(names.values())
    return {raw: f"{name} (listed as {raw})" if shown.count(name) > 1 else name
            for raw, name in names.items()}


def value_name(field: str, value: Any) -> str:
    """Display text for one stored value of ``field``."""
    key = str(value)
    table = VALUES.get(field, {})
    if key in table:
        return table[key]
    if key in SHARED:
        return SHARED[key]
    return key if not key.islower() else key.capitalize()
