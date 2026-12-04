# Car Value Prediction

Predicts the asking price of a used car from its make, model, year, mileage and
listing details. One XGBoost model, served through a Flask API and a Streamlit
dashboard.

| Metric | Cross-validation (5 folds) | Held-out test |
|---|---|---|
| R² | 0.852 | 0.862 |
| MAE | $2,711 | $2,659 |
| RMSE | $5,420 | $5,235 |

The model carries one price rule: more miles can never raise the estimate
(`final_model.monotone_constraints` in `src/conf/design.json`). Without it the
same settings scored 0.858 / 0.868, but 23% of mileage steps went the wrong way
(`python experiments/probe_prices.py`).

Price outliers were filtered on the whole dataset before the train/test split, so
these scores are optimistic for unusual listings. See
[docs/09_model_evaluation.md](docs/09_model_evaluation.md).

## Project structure

```
├── src
│   ├── conf           # project configuration (design.json) and config.py
│   ├── main           # training, prediction, evaluation and plots
│   ├── resources      # trained model, data split, metrics and predictions
│   ├── template_app   # all logic of the Flask application
│   └── utils          # helper functions
├── tests              # test suite, test_all.sh, Postman collection
├── docker-compose.yml # Flask API and Streamlit services
├── Dockerfile         # image that installs, tests and runs the application
├── logs.log           # log file, filled when the code runs
├── Readme.md
├── requirements.txt   # pip freeze of the application environment
├── run_app.py         # entry point of the Flask application
└── run.py             # entry point for local usage
```

Also in the repository, for the team workflow: `notebooks/`, `docs/`,
`reports/`, `experiments/` (model benchmarks and the earlier run logs and
metrics, not used to predict), `streamlit_app.py`, and the earlier stage scripts
in `src/`. Those stage scripts (`05`-`07`) still write to an `artifacts/` folder
if rerun; it is ignored by Git and not read by the application.

## Setup

Use Python 3.11. With `venv`:

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Or with conda:

```powershell
conda create --name car_value python=3.11
```

```powershell
conda activate car_value
```

```powershell
pip install -r requirements.txt
```

Optional extras: `requirements-experiments.txt` (rerun the benchmarks) and
`requirements-dev.txt` (also notebooks).

**Data:** the cleaned CSV is not in Git. Predicting needs no data file. The
training split built from it is in `src/resources/data/split_data.pkl`.

## Local usage

```powershell
python run.py predict --make toyota --model camry --year 2015 --mileage 90000
```

```powershell
python run.py predict --csv cars.csv --out predictions.csv
```

```powershell
python run.py train
```

```powershell
python run.py evaluate
```

```powershell
python run.py robustness
```

## Flask API

```powershell
python run_app.py
```

| Method and path | Purpose |
|---|---|
| `GET /health` | is the model loadable |
| `GET /model-info` | model, parameters, metrics |
| `POST /predict` | one car, a list, or `{"records": [...]}` |

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/predict -ContentType "application/json" -Body '{"make":"toyota","model":"camry","year":2015,"mileage":90000}'
```

**Postman:** import `tests/postman_collection.json`, start the API, then send the
requests in the collection.

## Streamlit dashboard

```powershell
streamlit run streamlit_app.py
```

Three pages: **Market insights** (prices in the data), **Model performance**
(accuracy, model comparison, weak spots) and **Price check** (fair price, range
and, given an asking price, a Good Deal / Fair Price / Overpriced verdict; the
band is set in `design.json` -> `verdict`). The API accepts `asking_price` too.

The Price check dropdowns depend on each other (make -> model -> year -> body
type -> fuel -> cylinders -> drive -> transmission). Drive, fuel, cylinders and
transmission list what the model was built with in that year, according to the
US EPA fuel economy data (https://www.fueleconomy.gov/feg/download.shtml);
body styles, heavy-duty trucks and big vans come from hand-written rules in
`src/conf/vehicle_rules.json`. The training listings only order the choices, and
decide alone for the few models the reference does not know. The page blocks
combinations that do not go together. CSV rows and API calls are not blocked,
but get a `consistency` column / `issues` list.

Rebuild the tables with `python -m src.main.compatibility` (training does it
automatically). To refresh the EPA reference, download `vehicles.csv.zip` and run
`python -I src/main/vehicle_specs_build.py vehicles.csv.zip src/resources/vehicle_specs.json`.

The sources and the cross-check against EPA and NHTSA are described in
[docs/10_car_list_sources.md](docs/10_car_list_sources.md). Every number and
message on the dashboard is explained in
[docs/11_dashboard_questions.md](docs/11_dashboard_questions.md).

The dashboard has a dark and a light theme (`.streamlit/config.toml`); switch
with System / Light / Dark in the top-right menu. The banner, cards and price
meter are in `src/main/ui.py`. It only listens on `localhost`.

## Docker

```powershell
docker build -t car-value-app .
```

```powershell
docker run --rm -p 5000:5000 car-value-app
```

```powershell
docker compose up --build
```

The build runs the test suite and fails if a test fails.

## Tests and logging

```powershell
python -m pytest -q
```

Every module logs to `logs.log` with time, level, module, function and line
number. `logs.log` is committed empty; after cloning, run
`git update-index --skip-worktree logs.log` so your local log entries never show
as changes. All settings live in `src/conf/design.json`; `src/conf/config.py` reads
them (`get_default("NUM_FOLDS")`, `get_default("SCORING")`).

## Version control

Work on a branch, then open a pull request into `main`:

```powershell
git checkout -b feature/my-change
```

```powershell
git add -A
```

```powershell
git commit -m "Describe the change"
```

```powershell
git push -u origin feature/my-change
```
