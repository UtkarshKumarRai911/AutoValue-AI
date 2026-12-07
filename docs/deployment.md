# Deployment checklist

## Prerequisites
- A hosted PostgreSQL database (Neon or Railway PostgreSQL).
- A Streamlit hosting service (Railway Docker deployment or Streamlit Community Cloud).
- A copy of the licensed source data, and permission to make any displayed records/derived artifacts publicly accessible. Review the source dataset's terms and attribution obligations before publishing.
- Check current plan pricing and resource limits before provisioning.

## 1. Seed the database
Run the benchmark and statistics commands from README, then set DATABASE_URL privately to the database owner URI. Run `python -m autovalue.database`. This uploads cleaned records, exact split membership, native CatBoost model and aggregate reports in one transaction. Rerunning replaces this app's snapshot only.

Use a dedicated database. Create a restricted login for the app in the provider console, with a strong generated password stored only in the provider's secret manager. Grant CONNECT on the database, USAGE on the schema and SELECT on av_vehicles and av_snapshot. Do not use the owner URL in the public app. Adapt names to the provisioned database and role.

## 2. Deploy
### Railway
Connect the repository and deploy its Dockerfile. Set DATABASE_URL as a private variable to the read-only URI, enable public networking, and use port 8501 or the platform-provided PORT. Health path: /_stcore/health. Check deployment logs for build or database errors.

### Streamlit Community Cloud
Connect GitHub, select this repo, main branch, dashboard/app.py and Python 3.13. Set DATABASE_URL as a top-level secret in the app's Advanced settings. Do not place the actual value in Git. If the platform does not expose that secret as an environment variable, configure the host to do so. The database is the only source of hosted model and data. No training runs at startup.

## 3. Acceptance checklist
- App is publicly reachable over HTTPS.
- Sidebar displays Data source: PostgreSQL.
- Select a known variant, run valuation, confirm nonempty estimate, interval and SHAP contributions.
- Verify comparables, SQL-generated market chart, diagnostics and aggregate CSV download.
- Confirm no database credentials are exposed; verify read-only access.
- Capture actual screenshots and add the verified public URL to README.

No hosted service has been provisioned by this repository alone. These steps require authorized provider accounts.
