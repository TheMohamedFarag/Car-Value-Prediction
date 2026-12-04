# Phase 4: Exploratory Data Analysis and Data Cleaning

## Input
- **Input file:** `data/interim/integrated_cars_raw.csv`
- **Initial dataset shape:** `(295,454, 14)`

## Cleaning Steps
- **Structural Deduplication & Schema Alignment:**
  - Dropped the completely empty `size` column (retaining 13 clean columns) and removed exact duplicate records before and after text standardization.
  - Converted `price`, `year`, and `mileage` to numeric integer types (`int64`) and dropped rows with missing core values.
- **Categorical Standardization & Entity Normalization:**
  - Replaced missing categorical values across all text columns with `unknown` and standardized formatting (`lowercase`, stripped extra whitespace).
  - Canonicalized brand names (`make`) into **42 unique standardized manufacturers** (e.g., mapping `chevy` $\rightarrow$ `chevrolet`, `vw` $\rightarrow$ `volkswagen`, `mercedes` $\rightarrow$ `mercedes-benz`).
  - Normalized `model` strings into **3,817 clean core models** by stripping redundant brand prefixes, unifying model codes (`f 150`/`f150` $\rightarrow$ `f-150`, `rav 4` $\rightarrow$ `rav4`, `cr v` $\rightarrow$ `cr-v`), removing noisy listing keywords (`4dr`, `sedan`, `clean title`), and grouping ultra-rare strings (`< 3` occurrences per make) into `other`.
  - Dropped unidentifiable listings where both `make` and `model` were `unknown`.
- **Domain & Business-Logic Filtering:**
  - Restricted `year` to the realistic modern/used vehicle market range (`1990`–`2026`), eliminating placeholder entries (e.g., `1900`) and antique outliers.
  - Filtered global `price` (`$1,000` to `$300,000`) and `mileage` (`10` to `400,000` miles) bounds.
  - Removed suspected down-payment traps (`year >= 2015` priced below `$2,500`) and suspicious near-zero odometer readings (`< 500` miles on pre-2023 vehicles).
  - Enforced annual usage sanity checks (`<= 45,000` miles/year).
  - Removed `parts only` title listings and standardized `cylinders` to `none` for `electric` vehicles.
- **Group-Wise Statistical Outlier Filtering (IQR):**
  - Applied group-wise IQR price filtering (`[max(1000, Q1 - 1.5*IQR), Q3 + 1.5*IQR]`) per `(make, model)` for groups with `>= 10` listings, followed by a secondary brand-level IQR pass (`2.0*IQR`) per `make` (`>= 15` listings) to eliminate contextual price anomalies (e.g., `$1,000` luxury cars or `$200,000` economy sedans).

## Final Validation
- Zero missing values (`0` NaNs) and zero duplicate rows.
- **42** unique standardized makes and **3,817** normalized models.
- All prices within `$1,000` to `$285,000`.
- Valid `year` (`1990`–`2026`) and `mileage` (`10`–`400,000` miles) values only.
- **Final dataset shape:** `(163,736, 13)` (`131,718` noisy, duplicate, or domain-invalid rows removed).

## EDA Findings
- **Price Distribution:** Strongly right-skewed, confirming that a log transformation (`log1p`) benefits regression modeling.
- **Vehicle Year:** Most vehicles were manufactured between 2008 and 2019, with newer model years showing a clear upward price trajectory.
- **Mileage Impact:** Strong negative relationship with price; higher mileage listings cluster tightly in lower price brackets.
- **Condition & Make:** `new` and `like new` vehicles command noticeably higher median prices than `fair` or `salvage` listings. Ford, Chevrolet, and Toyota are the most frequent makes, while Ram and GMC achieve the highest median prices among the top 10 common makes.

## Outputs
- **Notebook:** `notebooks/04_eda_and_cleaning.ipynb`
- **Cleaning script:** `src/data_cleaning.py`
- **Cleaned dataset:** `data/processed/cleaned_cars.csv`