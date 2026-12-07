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
python -m pytest -q tests/test_benchmark.py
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

## Next milestones

Runtime-test dashboard and SQL, add comparables and richer visualizations, validate model on newer data, then containerize and optionally deploy. No production deployment or external validation is claimed.
