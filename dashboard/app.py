"""Historical listing valuation demo. Run after training from repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from autovalue.data import FEATURES
from autovalue.train import prepare

st.set_page_config(page_title="AutoValue AI", layout="wide")
st.title("AutoValue AI | Historical vehicle valuation")
st.caption("Educational model trained on historical listing data; not a current market quote.")
if not Path("artifacts/model.joblib").exists():
    st.warning("Train the model first: python -m autovalue.train")
    st.stop()
@st.cache_resource
def load():
    return joblib.load("artifacts/model.joblib")
@st.cache_data
def data():
    return pd.read_csv("data/processed/cars.csv")
bundle, df = load(), data()
brand = st.selectbox("Brand", sorted(df.brand.dropna().unique()))
subset = df[df.brand == brand]
name = st.selectbox("Vehicle variant", sorted(subset.name.unique()))
examples = subset[subset.name == name]
year = st.number_input("Manufacturing year", int(df.year.min()), int(df.year.max()), int(examples.year.median()))
km = st.number_input("Kilometres driven", min_value=0, value=int(examples.km_driven.median()), step=1000)
def choose(col):
    vals = sorted(examples[col].dropna().unique())
    if not vals:
        vals = sorted(df[col].dropna().unique())
    return st.selectbox(col.replace("_"," ").title(), vals) if vals else np.nan
fuel, seller, transmission, owner = [choose(c) for c in ["fuel","seller_type","transmission","owner"]]
def optional(col):
    val = examples[col].median()
    return st.number_input(col.replace("_"," ").title(), min_value=0., value=float(val) if pd.notna(val) else 0.) or np.nan
engine, power, seats = [optional(c) for c in ["engine_cc","power_bhp","seats"]]
asking = st.number_input("Optional asking price (INR; 0 to skip)", min_value=0., step=10000.)
row = dict(zip(FEATURES,[name,brand,fuel,seller,transmission,owner,year,km,engine,power,seats]))
if st.button("Estimate historical price"):
    price = float(bundle["pipeline"].predict(prepare(pd.DataFrame([row])))[0])
    radius = bundle["radius"]
    lo, hi = max(0, price-radius), price+radius
    st.metric("Estimated price", f"₹{price:,.0f}")
    st.write(f"Nominal 90% calibrated interval: ₹{lo:,.0f} – ₹{hi:,.0f}")
    if asking > 0 and price > 0:
        st.metric("Asking price vs estimate", f"{(asking/price-1)*100:+.1f}%")
        st.caption("Difference is not proof of a good deal; condition, location and market date are unavailable.")
    if km > df.km_driven.max():
        st.warning("Odometer value exceeds the observed data range.")
st.subheader("Observed brand prices by model year")
st.line_chart(subset.groupby("year").price_inr.median())
