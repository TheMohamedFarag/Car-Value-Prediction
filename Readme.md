# Car Value Prediction

Predicts the fair market value of a used car from its make, model, year, mileage, and listing details, and classifies any asking price into a clear buying or selling verdict (**Good Deal**, **Fair Price**, or **Overpriced**). Powered by a tuned **XGBoost** regression pipeline served through a **Streamlit** dashboard, **Flask REST API**, and containerized **Docker** environment.

**[Live App](https://car-value-price-prediction.streamlit.app/)**

Collaborating with [Omar Essam](https://github.com/OmaarrEssam), [Khairy Mohamed](https://github.com/khairy-mo-001-cmd), and [Muhannad Ahmed](https://github.com/themuhannad)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

---

## Overview

| Member | Role | Key Responsibilities |
|---|---|---|
| **Mohamed Farag Mansour** *(Member 1)* | Data Collection & Integration | Collecting data from CSV, APIs & web scraping; unifying schemas & data types; integrating sources and refining merges post-EDA |
| **Omar Essam Mohamed** *(Member 2)* | Data Understanding & Cleaning | Exploratory Data Analysis (EDA), missing values & outlier analysis, and building the data cleaning pipeline |
| **Khairy Mohamed Khairy** *(Member 3)* | Preprocessing, Feature Engineering & Modeling | Train/test split, encoding & scaling pipeline, feature engineering, training & comparing regression models, hyperparameter tuning, and exporting the final model |
| **Muhannad Ahmed AbdelBadie** *(Member 4)* | Evaluation & Deployment | Initial & final model evaluation ($R^2$, MAE, RMSE), error analysis & plots, and building/deploying the Streamlit dashboard, Flask API & Docker setup |
| **Whole Team** | Business Understanding & Final Delivery | Problem definition, target & features scoping, testing, technical documentation, final report, and presentation |

Full pipeline: `data/` → `notebooks/` → `src/` → `src/resources/best_model.pkl` → `streamlit_app.py` / `run_app.py`

---

## Project Structure

```text
Car-Value-Prediction/
├── app_pages/
│   ├── market_insights.py
│   ├── model_performance.py
│   └── price_check.py
├── docs/
│   ├── 01_business_understanding.md
│   ├── 02_data_collection.md
│   ├── 03_data_integration.md
│   ├── 04_eda_and_cleaning.md
│   ├── 05_feature_engineering.md
│   ├── 06_machine_learning.md
│   ├── 07_hyperparameter_tuning_and_export.md
│   ├── 08_model_selection.md
│   ├── 09_model_evaluation.md
│   ├── 10_car_list_sources.md
│   └── 11_dashboard_questions.md
├── experiments/
│   ├── ablation.py
│   ├── confirm.py
│   ├── hardware.py
│   ├── probe_prices.py
│   ├── stage_a.py
│   ├── stage_b.py
│   └── results/
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_data_collection.ipynb
│   ├── 03_data_integration.ipynb
│   ├── 04_eda_and_cleaning.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_machine_learning.ipynb
│   ├── 07_hyperparameter_tuning_and_export.ipynb
│   ├── 08_model_tuning_gpu.ipynb
│   └── 09_model_evaluation.ipynb
├── reports/
│   ├── figures/
│   └── presentation/
│       └── Car_Value_Prediction_DEPI.pptx
├── src/
│   ├── conf/
│   │   ├── config.py
│   │   ├── design.json
│   │   └── vehicle_rules.json
│   ├── main/
│   │   ├── compatibility.py
│   │   ├── dashboard.py
│   │   ├── evaluation.py
│   │   ├── features.py
│   │   ├── labels.py
│   │   ├── model.py
│   │   ├── predict.py
│   │   ├── robustness.py
│   │   ├── text_normalize.py
│   │   ├── ui.py
│   │   └── vehicle_specs.py
│   ├── resources/
│   │   ├── best_model.pkl
│   │   ├── compatibility.json
│   │   ├── model_metadata.json
│   │   ├── vehicle_specs.json
│   │   ├── data/
│   │   └── metrics/
│   ├── template_app/
│   │   └── app.py
│   ├── utils/
│   │   ├── io.py
│   │   └── logger.py
│   ├── data_collection.py
│   ├── data_integration.py
│   └── data_cleaning.py
├── tests/
│   ├── postman_collection.json
│   ├── test_api.py
│   ├── test_dashboard.py
│   ├── test_evaluation.py
│   └── test_predict.py
├── .streamlit/
│   └── config.toml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run.py
├── run_app.py
├── streamlit_app.py
└── Readme.md
```

---

## Getting Started

### 1. Clone & Install

```bash
git clone [https://github.com/TheMohamedFarag/Car-Value-Prediction.git](https://github.com/TheMohamedFarag/Car-Value-Prediction.git)
cd Car-Value-Prediction
pip install -r requirements.txt
```

*(Optional: install `requirements-experiments.txt` to re-run benchmarks or `requirements-dev.txt` for notebooks and tests).*

### 2. Run Locally (CLI)

```bash
# Single car prediction
python run.py predict --make toyota --model camry --year 2015 --mileage 90000

# Batch CSV prediction
python run.py predict --csv cars.csv --out predictions.csv

# Train, evaluate, or run robustness checks
python run.py train
python run.py evaluate
python run.py robustness
```

### 3. Launch Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

The dashboard includes three interactive pages:
* **Market Insights:** Distributions and market trends across price bands, model years, mileage, and top makes.
* **Model Performance:** Cross-validation vs. held-out test metrics, 8-model comparison, and error analysis.
* **Price Check:** Single-car fair price estimator with likely price range, deal verdict, and CSV batch scoring.

### 4. Launch Flask REST API

```bash
python run_app.py
```

| Method & Endpoint | Description |
|---|---|
| `GET /health` | Check API and model readiness |
| `GET /model-info` | Inspect active model parameters and metrics |
| `POST /predict` | Predict price and deal verdict for single or batch JSON records |

### 5. Run with Docker

```bash
docker compose up --build
```

---

## Model Performance

Eight regression models were benchmarked using 5-fold cross-validation on **163,736 cleaned listings** (130,974 train / 32,744 held-out test). **XGBoost** was selected as the final production model.

| Model | CV $R^2$ | CV MAE | CV RMSE | Inference (1 car) | Artifact Size |
|---|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (Final)** | **0.8576** | **$2,656** | **$5,320** | 65 ms | 24.7 MB |
| LightGBM | 0.8544 | $2,678 | $5,379 | 77 ms | 8.1 MB |
| CatBoost | 0.8483 | $2,711 | $5,491 | 35 ms | 19.0 MB |
| HistGradientBoosting | 0.8420 | $2,778 | $5,604 | 79 ms | 4.6 MB |
| Random Forest | 0.8223 | $2,960 | $5,944 | 111 ms | 608.1 MB |
| Ridge | 0.7351 | $3,886 | $7,257 | 40 ms | 0.2 MB |
| Linear Regression | 0.7349 | $3,887 | $7,259 | 37 ms | 0.2 MB |
| Lasso | 0.7349 | $3,886 | $7,260 | 39 ms | 0.2 MB |

### Final Held-Out Test Evaluation (XGBoost)

| Metric | Training | 5-Fold CV | Held-Out Test |
|---|:---:|:---:|:---:|
| **$R^2$** | 0.953 | 0.857 | **0.868** |
| **MAE** | $1,944 | $2,654 | **$2,598** |
| **RMSE** | $3,070 | $5,322 | **$5,116** |

> **Note:** An optional monotonic mileage constraint (`final_model.monotone_constraints` in `src/conf/design.json`) is also supported to enforce non-increasing price estimates as mileage rises (Test $R^2$: `0.862`, MAE: `$2,659`). See [docs/09_model_evaluation.md](docs/09_model_evaluation.md) for full details.

---

## Contact

**Mohamed Farag Mansour** — [GitHub](https://github.com/TheMohamedFarag) · [LinkedIn](https://www.linkedin.com/in/mohamed-farag-37105134b/)

**Omar Essam Mohamed** — [GitHub](https://github.com/OmaarrEssam) · [LinkedIn](https://www.linkedin.com/in/omar-essam-mohamed/)

**Khairy Mohamed Khairy** — [GitHub](https://github.com/khairy-mo-001-cmd) · [LinkedIn](https://www.linkedin.com/in/khairy-mohamed/)

**Muhannad Ahmed AbdelBadie** — [GitHub](https://github.com/themuhannad) · [LinkedIn](https://www.linkedin.com/in/muhannadyoussef/)