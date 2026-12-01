from pathlib import Path
import re
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "integrated_cars_raw.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_cars.csv"

df = pd.read_csv(INPUT_PATH, low_memory=False)
initial_rows = len(df)
print(f"Initial raw rows: {initial_rows:,}")

# 1. Drop high-missingness column & initial exact duplicates
if "size" in df.columns:
    df = df.drop(columns=["size"]).copy()

df = df.drop_duplicates().copy()

# 2. Clean currency/comma formatting, enforce numeric types & drop missing core values
for col in ["price", "year", "mileage"]:
    if df[col].dtype == "object":
        df[col] = df[col].astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["price", "year", "mileage"]).copy()

# 3. Standardize text columns
categorical_cols = [
    "make",
    "model",
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "type",
    "data_source",
]

for column in categorical_cols:
    if column in df.columns:
        df[column] = (
            df[column]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .replace({"": "unknown", "nan": "unknown", "none": "unknown", "null": "unknown"})
        )

# 4. Canonicalize brand names (`make`)
MAKE_MAP = {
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
df["make"] = df["make"].replace(MAKE_MAP)

# Drop rows where BOTH make and model are unknown
df = df[~((df["make"] == "unknown") & (df["model"] == "unknown"))].copy()

# 5. Normalize `model` names (remove brand prefix, unify codes, strip ad spam)
def normalize_model(row):
    make = row["make"]
    model = row["model"]
    if model == "unknown":
        return "unknown"

    if make != "unknown" and model.startswith(make + " "):
        model = model[len(make) + 1 :].strip()

    model = re.sub(r"[^a-z0-9\s\-]", " ", model)
    model = re.sub(r"\s+", " ", model).strip()

    model = re.sub(r"\bf[\s\-]?150\b", "f-150", model)
    model = re.sub(r"\bf[\s\-]?250\b", "f-250", model)
    model = re.sub(r"\bf[\s\-]?350\b", "f-350", model)
    model = re.sub(r"\brav[\s\-]?4\b", "rav4", model)
    model = re.sub(r"\bcr[\s\-]?v\b", "cr-v", model)
    model = re.sub(r"\bhr[\s\-]?v\b", "hr-v", model)
    model = re.sub(r"\bcx[\s\-]?5\b", "cx-5", model)
    model = re.sub(r"\bcx[\s\-]?9\b", "cx-9", model)
    model = re.sub(r"\b3[\s\-]?series\b", "3-series", model)
    model = re.sub(r"\b5[\s\-]?series\b", "5-series", model)
    model = re.sub(r"\bc[\s\-]?class\b", "c-class", model)
    model = re.sub(r"\be[\s\-]?class\b", "e-class", model)

    tokens = [
        t for t in model.split(" ")
        if t not in {"4dr", "2dr", "sedan", "suv", "awd", "4wd", "fwd", "rwd", "clean", "title"}
    ]
    if not tokens:
        return "unknown"
    return " ".join(tokens[:2])

df["model"] = df.apply(normalize_model, axis=1)

# Re-drop rows that became completely unknown after normalization
df = df[~((df["make"] == "unknown") & (df["model"] == "unknown"))].copy()

# 6. Domain & Logical Validity Rules
df = df[df["year"].between(1990, 2026)].copy()
df = df[df["price"].between(1_000, 300_000)].copy()
df = df[df["mileage"].between(10, 400_000)].copy()

# Down-payment / fake low-price trap: newer cars (2015+) priced under $2,500
df = df[~((df["year"] >= 2015) & (df["price"] < 2_500))].copy()

# Suspicious near-zero mileage (< 500 miles) on older cars (< 2023)
df = df[~((df["year"] < 2023) & (df["mileage"] < 500))].copy()

# Impossible annual mileage (> 45,000 miles/year)
car_age = (2026 - df["year"]).clip(lower=1)
miles_per_year = df["mileage"] / car_age
df = df[miles_per_year <= 45_000].copy()

# Remove "parts only" listings & fix electric vehicle cylinder inconsistencies
if "title_status" in df.columns:
    df = df[df["title_status"] != "parts only"].copy()

if "fuel" in df.columns and "cylinders" in df.columns:
    df.loc[df["fuel"] == "electric", "cylinders"] = "none"

# Group ultra-rare noisy model strings (< 3 valid occurrences per make) into "other"
model_counts = df.groupby(["make", "model"])["model"].transform("count")
df.loc[(df["model"] != "unknown") & (model_counts < 3), "model"] = "other"

# 7. Group-wise IQR Price Outlier Filtering per (make, model)
# Exclude "other" and "unknown" buckets so distinct rare models aren't penalized together
g_cnt = df.groupby(["make", "model"])["price"].transform("count")
g_q1 = df.groupby(["make", "model"])["price"].transform(lambda s: s.quantile(0.25))
g_q3 = df.groupby(["make", "model"])["price"].transform(lambda s: s.quantile(0.75))
g_iqr = g_q3 - g_q1

is_specific_model = ~df["model"].isin(["other", "unknown"])
valid_model = (
    (~is_specific_model)
    | (g_cnt < 10)
    | (g_iqr <= 0)
    | df["price"].between((g_q1 - 1.5 * g_iqr).clip(lower=1_000), g_q3 + 1.5 * g_iqr)
)
df = df[valid_model].copy()

# 8. Final type casting & deduplication
df["price"] = df["price"].astype("int64")
df["year"] = df["year"].astype("int64")
df["mileage"] = df["mileage"].astype("int64")
df = df.drop_duplicates().reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("-" * 50)
print("Domain & Statistical Cleaning Completed Successfully.")
print(f"Saved file: {OUTPUT_PATH}")
print(f"Initial rows: {initial_rows:,} -> Final rows: {len(df):,} (Removed {initial_rows - len(df):,})")
print(f"Final shape: {df.shape}")
print(f"Unique makes: {df['make'].nunique():,} | Unique models: {df['model'].nunique():,}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Year range: {df['year'].min()} to {df['year'].max()}")
print(f"Price range: ${df['price'].min():,.0f} to ${df['price'].max():,.0f}")
print(f"Mileage range: {df['mileage'].min():,.0f} to {df['mileage'].max():,.0f}")