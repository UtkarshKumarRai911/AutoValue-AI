# AutoValue AI

An independent data science portfolio project for historical Indian used-car valuation and market intelligence. Not affiliated with CARS24 or CarDekho.

## Business questions
- What price does a historical listing's specification suggest?
- How do age, mileage, fuel, ownership and transmission relate to asking prices?
- How much does prediction error vary across vehicle segments?
- Which listings are unusually priced relative to the model?

## Status
Initial implementation: cleaning, reproducible grouped model evaluation, split-conformal intervals, EDA, PostgreSQL analytics, Streamlit valuation interface and tests. Real-data training results are not yet verified. No accuracy claims are made.

## Data
Use [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `Car details v3.csv` (reported ~8,128 rows). Source labels the target selling_price; completed transactions and observation dates are not verified. Treat estimates as historical dataset prices, not live quotes. Source dataset has its own ODbL/DbCL licensing; the MIT license here applies to code only. Raw data and trained artifacts are excluded from Git.

Download the CSV from Kaggle and save it as `data/raw/Car details v3.csv`. Optional CLI: `kaggle datasets download -d nehalbirla/vehicle-dataset-from-cardekho -p data/raw --unzip`.

## Quick start (Python 3.11)
```bash
python -m venv .venv
# Activate: Windows: .venv\Scripts\activate ; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m autovalue.data "data/raw/Car details v3.csv"
python -m autovalue.train
python -m autovalue.eda
python -m pytest -q
python -m streamlit run dashboard/app.py
```
Outputs are written under data/processed and artifacts. Train before running the dashboard. Load only trusted local joblib artifacts.

## Evaluation design
Exact duplicate normalized rows are removed. Records with identical normalized model name, year, odometer, fuel, transmission, owner and seller are grouped before splitting to reduce duplicate leakage. The test set is held out; model selection uses grouped cross-validation on the training partition only. A separate calibration partition estimates an empirical 90% split-conformal prediction interval; test coverage and width are reported. This is a historical grouped random split, not a temporal validation. Same-model generalization and current market calibration require additional datasets. Numeric imputation and categorical encoding fit on training folds only. Metrics are INR MAE, RMSE and R², with brand-segment errors. No target-derived predictors.

## SQL
Install PostgreSQL and run `psql -d autovalue -f sql/schema.sql`. From the repository root, use `psql -d autovalue -f sql/load.sql` after cleaning, then `psql -d autovalue -f sql/business_analytics.sql`. The load script replaces the analysis table transactionally.

## Next milestones
Real-data audit and reproducible metrics; adjusted statistical analysis and confidence intervals; boosted model tuning; SHAP explanation and comparable vehicle analysis; deploy only after validating results. AWS is optional.
