"""Historical listing valuation and model diagnostics. Run from repository root."""
from pathlib import Path
import sys,json,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool
from autovalue.benchmark import FEATURES,CAT,prepare,split
from autovalue.market import comparables,market_summary
from autovalue.database import read_snapshot, sql_market_summary, sql_mix

st.set_page_config(page_title="AutoValue AI",layout="wide")
st.title("AutoValue AI")
st.caption("Historical Indian used-car valuation · Market intelligence · Explainable ML")
st.info("Historical dataset, not a current market quote. Manufacturing years 1983–2020 for the original dataset.")
# Hosted deployments must configure DATABASE_URL; CSV mode is for local development only.
dsn=os.environ.get("DATABASE_URL")
if not dsn and not Path("artifacts/model.joblib").exists():
    st.warning("Configure DATABASE_URL or run the benchmark command in README first.")
    st.stop()
if not dsn and not Path("data/processed/cars.csv").exists():
    st.warning("Processed data is missing. Run the benchmark command first.")
    st.stop()

@st.cache_resource
def load():
    return joblib.load("artifacts/model.joblib")

@st.cache_data
def data():
    return pd.read_csv("data/processed/cars.csv",dtype={"group_id":str})

@st.cache_resource(ttl=300, show_spinner="Loading PostgreSQL snapshot…")
def database_snapshot(connection_url):
    return read_snapshot(connection_url)

if dsn:
    try:
        bundle,df,reference,reports=database_snapshot(dsn)
    except Exception:
        st.error("PostgreSQL snapshot unavailable. Check the database connection and run the seeding command. No CSV fallback was used.")
        st.stop()
    st.sidebar.success("Data source: PostgreSQL")
else:
    bundle,df=load(),data()
    reference,_,_=split(df)
    reports={}
    st.sidebar.info("Data source: local CSV (development mode)")
st.sidebar.caption("The model and reference records come from the same snapshot in PostgreSQL mode.")
a,b,c=st.columns(3)
a.metric("Historical records",f"{len(df):,}")
b.metric("Vehicle brands",int(df.brand.nunique()))
c.metric("Median recorded price",f"₹{df.price_inr.median():,.0f}")
valuation,market,diagnostics=st.tabs(["Vehicle valuation","Market analysis","Model diagnostics"])
with valuation:
    brand=st.selectbox("Brand",sorted(df.brand.dropna().unique()))
    subset=df[df.brand==brand]
    name=st.selectbox("Vehicle variant",sorted(subset.name.unique()))
    examples=subset[subset.name==name]
    year=st.number_input("Manufacturing year",int(df.year.min()),int(df.year.max()),int(examples.year.median()))
    km=st.number_input("Kilometres driven",min_value=0,value=int(examples.km_driven.median()),step=1000)
    def choose(col):
        vals=sorted(examples[col].dropna().unique()) or sorted(df[col].dropna().unique())
        return st.selectbox(col.replace("_"," ").title(),vals) if vals else "unknown"
    fuel,seller,transmission,owner=[choose(c) for c in ["fuel","seller_type","transmission","owner"]]
    def optional(col):
        val=examples[col].median()
        return st.number_input(col.replace("_"," ").title(),min_value=0.,value=float(val) if pd.notna(val) else 0.) or np.nan
    engine,power,seats=[optional(c) for c in ["engine_cc","power_bhp","seats"]]
    asking=st.number_input("Optional asking price (INR; 0 to skip)",min_value=0.,step=10000.)
    row=dict(zip(FEATURES,[name,brand,fuel,seller,transmission,owner,year,km,engine,power,seats]))
    if st.button("Estimate historical price"):
        features=prepare(pd.DataFrame([row]))
        price=float(bundle["pipeline"].predict(features)[0])
        r=bundle["radius"]
        st.metric("Estimated price",f"₹{price:,.0f}")
        st.write(f"Nominal 90% interval: ₹{max(0,price-r):,.0f} – ₹{price+r:,.0f}")
        if asking>0 and price>0:
            st.metric("Asking price vs estimate",f"{(asking/price-1)*100:+.1f}%")
            st.caption("Not a guaranteed deal; condition, location and observation date are unavailable.")
        if km>df.km_driven.max() or year not in examples.year.values:
            st.warning("Input is outside observed range for odometer or model years for this variant.")
        if bundle.get("model_name")=="catboost":
            sv=bundle["pipeline"].get_feature_importance(Pool(features,cat_features=CAT),type="ShapValues",thread_count=2)[0]
            st.subheader("Individual prediction contributions (INR)")
            st.caption(f"Base prediction ₹{sv[-1]:,.0f}. Signed SHAP contributions add to the estimate.")
            st.bar_chart(pd.Series(sv[:-1],index=FEATURES,name="SHAP contribution (INR)").sort_values())
    st.subheader("Historical comparable vehicles")
    matches=comparables(reference,row,k=5)
    if matches.empty:
        st.info("No training-set comparable vehicles for this brand.")
    else:
        st.caption(f"Match scope: {matches.match_scope.iloc[0]}. Ranked by specifications, not price; one record per heuristic group.")
        st.metric("Median comparable price",f"₹{matches.price_inr.median():,.0f}")
        st.dataframe(matches[["name","year","km_driven","fuel","transmission","price_inr","distance"]],hide_index=True)
        st.caption("Distances are heuristic, lower is closer. Historical references are not current offers or independent valuations.")
with market:
    st.subheader("Historical median prices by brand and year")
    brands=sorted(df.brand.unique())
    b=st.multiselect("Brands",brands,default=[x for x in ["maruti","hyundai"] if x in brands] or brands[:2])
    selected=df[df.brand.isin(b)]
    if not selected.empty:
        try:
            agg=sql_market_summary(dsn,b) if dsn else market_summary(selected)
            mix=sql_mix(dsn,b) if dsn else selected.groupby(["fuel","transmission"]).size().reset_index(name="n")
        except Exception:
            st.error("PostgreSQL analytical query failed.")
            st.stop()
        if not agg.empty:
            st.line_chart(agg.pivot(index="year",columns="brand",values="median"))
            st.dataframe(agg,hide_index=True)
        else:
            st.info("No brand-year cells meet the minimum count of 10.")
        st.caption("Cross-sectional comparisons; cells with fewer than 10 records excluded.")
        st.dataframe(selected.groupby("brand").price_inr.agg(["count","median","mean"]))
        st.subheader("Fuel and transmission mix")
        st.bar_chart(mix.pivot(index="fuel",columns="transmission",values="n").fillna(0))
        st.download_button("Download aggregated brand-year results",agg.to_csv(index=False),"market_summary.csv","text/csv")
with diagnostics:
    path=Path("artifacts/metrics.json")
    if "metrics" in reports or (not dsn and path.exists()):
        m=reports.get("metrics") if dsn else json.loads(path.read_text())
        c1,c2,c3=st.columns(3)
        c1.metric("Test R²",f"{m['test']['r2']:.3f}")
        c2.metric("Test MAE",f"₹{m['test']['mae_inr']:,.0f}")
        c3.metric("Test row interval coverage",f"{100*m['interval']['test_row_coverage']:.1f}%")
        st.subheader("Cross-validation MAE")
        st.bar_chart(pd.Series({k:v["mean"] for k,v in m["cv_mae_inr"].items()}))
    for f,label in [("shap_importance.csv","Global SHAP importance"),("brand_errors.csv","Test errors by brand")]:
        p=Path("artifacts")/f
        key=f.removesuffix(".csv")
        if key in reports or (not dsn and p.exists()):
            st.subheader(label)
            st.dataframe(pd.DataFrame(reports[key]) if dsn else pd.read_csv(p))
    s=Path("artifacts/statistics.json")
    if "statistics" in reports or (not dsn and s.exists()):
        result=reports.get("statistics") if dsn else json.loads(s.read_text())
        st.subheader("Adjusted transmission association")
        st.metric("Automatic versus manual",f"{result['adjusted_geometric_price_difference_pct']:+.2f}%")
        st.write("95% CI:",result["ci95_pct"],"p-value:",result["p_value"])
        st.caption(result["limitations"])
