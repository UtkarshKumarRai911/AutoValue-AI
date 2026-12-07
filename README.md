# AutoValue AI

An independent data science portfolio project for historical Indian used-car valuation and market intelligence. Not affiliated with CARS24 or CarDekho.

## Results (reproduced on CarDekho v3)

| Model | 5-fold grouped CV MAE |
|---|---:|
| Median baseline | ₹276,552 |
| Ridge (log target) | ₹91,996 |
| Random Forest | ₹85,777 |
| CatBoost (selected) | ₹83,823 |

On 1,386 untouched test records: **R² = 0.9010**, **MAE = ₹82,340**, RMSE = ₹159,740. MAE was 70.51% lower than the training-median baseline on the same test set. Nominal 90% group-calibrated intervals covered 90.04% of test rows and 89.51% of test groups. The mean interval width was ₹323,516: uncertainty is substantial.

The raw data had 8,128 rows; 1,202 duplicates were removed, leaving 6,926 rows and 6,527 heuristic vehicle groups. See [metrics](reports/metrics.json), [brand-wise errors](reports/brand_errors.csv), [SHAP importance](reports/shap_importance.csv) and [statistical analysis](reports/statistics.json).

## Statistical analysis

A complete-case log-linear regression on 6,717 rows, with group-clustered standard errors, associates automatic transmission with a 9.11% higher conditional geometric price (95% CI 6.37–11.92%, p=1.95e-11), controlling for observed brand, year, mileage, power, engine, fuel, ownership, seller type and seats. This is not causal; vehicle condition, specific variants, location and listing dates are unobserved.

## Reproduce (Python 3.13, CPU)

Download [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `Car details v3.csv`, to `data/raw/`. The dataset has separate licensing; MIT covers the code, not the data. No dataset or trained binary is redistributed. The uploaded source CSV SHA256 was `1b2a30b2f36fd246366773fe5375399692f1a113890ad2a6d464b8c8deaadadb`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m autovalue.benchmark "data/raw/Car details v3.csv"
python -m autovalue.statistics
python -m autovalue.eda
python -m autovalue.market
python -m pytest -q tests/test_benchmark.py tests/test_market.py
python -m streamlit run dashboard/app.py
```

The benchmark supersedes the original baseline scripts `autovalue.data` and `autovalue.train`. Do not run those scripts afterward, as they would overwrite the benchmark data/model. Training uses pinned versions of the main scientific libraries and fixed seeds. Small differences across platforms are possible. The benchmark and four new unit tests were executed successfully on CPU; the Streamlit UI and PostgreSQL integration are not yet runtime-tested. Use only trusted locally generated joblib artifacts.

## Methodology and limitations

- Group by normalized vehicle variant name, model year and odometer value; all records from a group stay within one partition. This reduces obvious duplicates but cannot prove identity without VINs.
- Split 60/20/20 by groups for training, independent calibration and held-out testing. Five-fold grouped CV chooses the model on training groups alone.
- Fit imputation and encoding inside each fold. CatBoost uses native categorical features, and missing numeric features are handled natively. Target is excluded from predictors.
- Split-conformal radius uses the maximum absolute residual within each calibration group, then a finite-sample 90% quantile. Exchangeability between calibration and future groups is an assumption.
- CatBoost SHAP summaries measure average absolute feature contributions in INR on the test set. SHAP explains model output, not causal price effects.
- Manufacturing years span 1983–2020, listing dates and transaction status are unknown. This is not a live 2026 valuation service; random grouped validation does not measure temporal generalization.
- Do not interpret model-year price comparisons as longitudinal depreciation, or a positive price gap as a guaranteed deal.

## PostgreSQL

Create a database called autovalue, then from the repository root run `psql -d autovalue -f sql/schema.sql`, `psql -d autovalue -f sql/load.sql`, and `psql -d autovalue -f sql/business_analytics.sql`. The load script replaces the analysis table transactionally.

## Market intelligence and comparables

Run `python -m autovalue.market` to produce brand-year price distributions (median, quartiles and counts), brand summaries, and fuel/transmission summaries. Suppress cells with fewer than 10 records. The dashboard uses only original training records for comparable retrieval, preferring the same variant when enough distinct groups exist, otherwise the same brand. A transparent weighted specification distance ranks candidates without using their prices. Distances are heuristic and have not been independently validated. Displayed prices are historical.

## Container deployment

Build `docker build -t autovalue-ai .` after generating local model artifacts. From the repository root:

```bash
docker run --rm -p 127.0.0.1:8501:8501 --mount type=bind,source="$(pwd)/data",target=/app/data,readonly --mount type=bind,source="$(pwd)/artifacts",target=/app/artifacts,readonly autovalue-ai
```

Open http://localhost:8501. On PowerShell, replace $(pwd) with the appropriate absolute directory path if required. Data and model artifacts stay outside the image. The Dockerfile is prepared for deployment but image build and external hosting have not been verified. Do not publish the raw data or artifacts without checking their licenses.

## PostgreSQL-backed hosted dashboard

The application supports a real PostgreSQL snapshot containing ordered, cleaned vehicle rows, their training/calibration/test membership, native CatBoost model bytes and aggregate diagnostic reports. The dashboard executes parameterized PostgreSQL queries for brand/year quartiles and fuel/transmission mix; comparable prices use training records only. It does not require a CSV or joblib file on the hosting server. The seed command replaces one dedicated snapshot transactionally, not the legacy cars table. Native CatBoost serialization avoids loading pickle from the database.

After training locally and generating statistics, set the **admin** database connection URI as the DATABASE_URL environment variable (use TLS for remote databases). Then run:

```bash
python -m autovalue.database
```

For the deployed dashboard, set DATABASE_URL to a read-only connection URI for the same database (see [deployment guide](docs/deployment.md)). Never commit credentials. If the database cannot be reached, the dashboard shows an error rather than silently switching to CSV. Local development without DATABASE_URL still supports the earlier CSV workflow.

Deployment instructions: [docs/deployment.md](docs/deployment.md). The public service and new DB-backed workflow are not yet verified.

## Testing and next milestones

Seven benchmark/market unit tests passed locally. The new CI workflow adds a synthetic end-to-end dashboard smoke test and PostgreSQL schema/load/query integration test; their latest run status is available under Actions. Streamlit, PostgreSQL and Docker were not available in the local execution environment. Independent validation on newer data and cloud deployment are future milestones. Optional Optuna/MLflow experiments are documented separately; no tuned model performance is claimed. No production deployment or external validation is claimed.
