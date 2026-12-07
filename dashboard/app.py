"""Historical listing valuation and model diagnostics. Run from repository root."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool
from autovalue.benchmark import FEATURES,CAT,prepare

st.set_page_config(page_title="AutoValue AI",layout="wide")
st.title("AutoValue AI | Historical vehicle valuation")
st.caption("Educational model on historical records, not a current market quote.")
if not Path("artifacts/model.joblib").exists() or not Path("data/processed/cars.csv").exists():
    st.warning("Run the benchmark command in README first.")
    st.stop()

@st.cache_resource
def load():
    return joblib.load("artifacts/model.joblib")

@st.cache_data
def data():
    return pd.read_csv("data/processed/cars.csv")

bundle,df=load(),data()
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
with market:
    st.subheader("Historical median prices by brand and year")
    b=st.multiselect("Brands",sorted(df.brand.unique()),default=["maruti","hyundai"])
    selected=df[df.brand.isin(b)]
    if not selected.empty:
        agg=selected.groupby(["year","brand"]).price_inr.agg(["median","size"]).reset_index()
        st.line_chart(agg[agg["size"]>=10].pivot(index="year",columns="brand",values="median"))
        st.caption("Cross-sectional comparisons; cells with fewer than 10 records excluded.")
        st.dataframe(selected.groupby("brand").price_inr.agg(["count","median","mean"]))
with diagnostics:
    path=Path("artifacts/metrics.json")
    if path.exists():
        m=json.loads(path.read_text())
        c1,c2,c3=st.columns(3)
        c1.metric("Test R²",f"{m['test']['r2']:.3f}")
        c2.metric("Test MAE",f"₹{m['test']['mae_inr']:,.0f}")
        c3.metric("Test row interval coverage",f"{100*m['interval']['test_row_coverage']:.1f}%")
        st.subheader("Cross-validation MAE")
        st.bar_chart(pd.Series({k:v["mean"] for k,v in m["cv_mae_inr"].items()}))
    for f,label in [("shap_importance.csv","Global SHAP importance"),("brand_errors.csv","Test errors by brand")]:
        p=Path("artifacts")/f
        if p.exists():
            st.subheader(label)
            st.dataframe(pd.read_csv(p))
    s=Path("artifacts/statistics.json")
    if s.exists():
        result=json.loads(s.read_text())
        st.subheader("Adjusted transmission association")
        st.metric("Automatic versus manual",f"{result['adjusted_geometric_price_difference_pct']:+.2f}%")
        st.write("95% CI:",result["ci95_pct"],"p-value:",result["p_value"])
        st.caption(result["limitations"])
