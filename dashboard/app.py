"""AutoValue AI — historical vehicle valuation and market intelligence."""
from pathlib import Path
import os
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool
from autovalue.benchmark import FEATURES, CAT, prepare, split
from autovalue.market import comparables, market_summary
from autovalue.database import read_snapshot, sql_market_summary, sql_mix

ROOT = Path(__file__).resolve().parent
NAVY = "#132B42"
TEAL = "#087E83"
PALETTE = [TEAL, "#4969B2", "#D18337", "#7865A8", "#B05A7A", "#6C8794"]
FEATURE_NAMES = {
    "name": "Vehicle variant", "brand": "Brand", "year": "Manufacturing year",
    "km_driven": "Distance driven", "engine_cc": "Engine capacity",
    "power_bhp": "Engine power", "fuel": "Fuel", "seller_type": "Seller type",
    "transmission": "Transmission", "owner": "Ownership", "seats": "Seats",
}
MODEL_NAMES = {"median": "Median baseline", "ridge_log": "Ridge regression",
               "random_forest": "Random forest", "catboost": "CatBoost"}

st.set_page_config(page_title="AutoValue AI | Vehicle Intelligence", page_icon="🚘",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("<style>" + (ROOT / "style.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)

def money(value):
    return f"₹{value:,.0f}"

def chart(base, height=300):
    return (base.properties(height=height)
            .configure_view(stroke=None)
            .configure_axis(labelColor="#53677B", titleColor=NAVY,
                            gridColor="#E4EAF0", domain=False, tickSize=0,
                            labelFontSize=11, titleFontSize=12)
            .configure_legend(labelColor=NAVY, titleColor=NAVY, orient="bottom")
            .configure(background="transparent"))

def display_chart(base, height=300):
    st.altair_chart(chart(base, height), use_container_width=True)

def section(label, title, description):
    st.markdown(f'<div class="av-kicker">{label}</div>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(description)

st.markdown("""
<div class="av-hero">
  <div class="av-hero-copy">
    <div class="av-eyebrow"><span class="av-dot"></span> AUTOMOTIVE INTELLIGENCE / INDIA</div>
    <h1>Know what drives<br/>a car's value.</h1>
    <p>Machine learning meets market research. Explore historical vehicle prices,
       compare similar cars and understand every prediction.</p>
    <div class="av-chips"><span>CatBoost ML</span><span>SHAP explainability</span><span>PostgreSQL analytics</span></div>
  </div>
  <svg class="av-car" viewBox="0 0 360 190" fill="none" aria-hidden="true">
    <defs><linearGradient id="body" x1="0" y1="0" x2="1" y2="1">
      <stop stop-color="#B8F4E4"/><stop offset="1" stop-color="#2E9B9D"/></linearGradient></defs>
    <path d="M16 157H344M42 168H318M68 179H292" stroke="#C3F7EA" opacity=".16"/>
    <path d="M36 116L50 91 89 82 124 44Q137 31 158 31H214Q234 32 249 47L285 81 318 88Q337 94 339 114L342 136H24L26 121Z"
      stroke="url(#body)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M100 79L139 43H176V79ZM187 43H214Q227 43 237 54L261 79H187Z"
      fill="#65D8C9" fill-opacity=".16" stroke="#A9EEE1" stroke-width="1.8"/>
    <path d="M185 86V127M101 88L94 118M262 86L275 117M36 108H66L74 100M310 101H332"
      stroke="#A9EEE1" stroke-width="1.8" stroke-linecap="round"/>
    <circle cx="83" cy="137" r="25" fill="#102F43" stroke="#A9EEE1" stroke-width="3"/>
    <circle cx="83" cy="137" r="11" stroke="#50D4C4" stroke-width="2"/>
    <circle cx="283" cy="137" r="25" fill="#102F43" stroke="#A9EEE1" stroke-width="3"/>
    <circle cx="283" cy="137" r="11" stroke="#50D4C4" stroke-width="2"/>
    <path d="M13 65H69M291 35H348M303 43H348" stroke="#65D8C9" stroke-width="2" opacity=".55"/>
  </svg>
</div>
""", unsafe_allow_html=True)
st.caption("Research prototype using historical CarDekho data. Not a current market quote or a guarantee of resale value.")

dsn = os.environ.get("DATABASE_URL")
if not dsn:
    try:
        dsn = st.secrets.get("DATABASE_URL")
    except (FileNotFoundError, KeyError):
        dsn = None
if not dsn and (not Path("artifacts/model.joblib").exists() or
                not Path("data/processed/cars.csv").exists()):
    st.warning("Configure DATABASE_URL or run the benchmark command in README first.")
    st.stop()

@st.cache_resource
def load():
    return joblib.load("artifacts/model.joblib")

@st.cache_data
def data():
    return pd.read_csv("data/processed/cars.csv", dtype={"group_id": str})

@st.cache_resource(ttl=300, show_spinner="Connecting to the vehicle database…")
def database_snapshot(connection_url):
    return read_snapshot(connection_url)

@st.cache_data(ttl=300, show_spinner=False)
def database_market(connection_url, brands):
    return sql_market_summary(connection_url, brands), sql_mix(connection_url, brands)

if dsn:
    try:
        bundle, df, reference, reports = database_snapshot(dsn)
    except Exception:
        st.error("PostgreSQL snapshot unavailable. Check the connection and seeding configuration. No CSV fallback was used.")
        st.stop()
else:
    bundle, df = load(), data()
    reference, _, _ = split(df)
    reports = {}

def report(key, csv=False):
    if dsn:
        return reports.get(key)
    path = Path("artifacts") / (key + (".csv" if csv else ".json"))
    if path.exists():
        return pd.read_csv(path).to_dict("records") if csv else json.loads(path.read_text())
    return None

metrics = report("metrics")
st.sidebar.markdown("## AutoValue / AI")
st.sidebar.caption("VEHICLE INTELLIGENCE WORKSPACE")
page = st.sidebar.radio("Workspace", ["Valuation studio", "Market explorer", "Model lab"],
                        label_visibility="collapsed")
st.sidebar.divider()
if dsn:
    st.sidebar.success("Data source: PostgreSQL")
else:
    st.sidebar.info("Data source: local CSV")
st.sidebar.caption(f"Model: {MODEL_NAMES.get(bundle.get('model_name'), 'Regression model')}")
st.sidebar.caption(f"Dataset: {int(df.year.min())}–{int(df.year.max())} model years")
st.sidebar.markdown("[Source code ↗](https://github.com/UtkarshKumarRai911/AutoValue-AI)")
st.sidebar.caption("Independent academic portfolio project. Not affiliated with CARS24 or CarDekho.")

a, b, c, d = st.columns(4)
a.metric("Historical records", f"{len(df):,}")
b.metric("Vehicle brands", int(df.brand.nunique()))
c.metric("Median recorded price", money(df.price_inr.median()))
d.metric("Held-out test R²", f"{metrics['test']['r2']:.3f}" if metrics else "—")
st.divider()

if page == "Valuation studio":
    section("01 / VALUATION", "Vehicle valuation studio",
            "Choose a historical vehicle configuration to estimate its recorded price.")
    left, right = st.columns([1, 1.28], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Vehicle profile")
            brands = sorted(df.brand.dropna().unique())
            brand = st.selectbox("Brand", brands, index=brands.index("maruti") if "maruti" in brands else 0,
                                 format_func=str.title)
            subset = df[df.brand == brand]
            names = sorted(subset.name.unique())
            name = st.selectbox("Vehicle variant", names, format_func=str.title)
            examples = subset[subset.name == name]
            key = f"{brand}:{name}:"
            x, y = st.columns(2)
            year = x.number_input("Manufacturing year", int(df.year.min()), int(df.year.max()),
                                  int(examples.year.median()), key=key+"year")
            km = y.number_input("Kilometres driven", min_value=0, value=int(examples.km_driven.median()),
                                step=1000, key=key+"km")
            def choose(col, parent):
                vals = sorted(examples[col].dropna().unique()) or sorted(df[col].dropna().unique())
                return parent.selectbox(FEATURE_NAMES[col], vals, format_func=str.title,
                                        key=key+col) if vals else "unknown"
            x, y = st.columns(2)
            fuel, transmission = choose("fuel", x), choose("transmission", y)
            x, y = st.columns(2)
            seller, owner = choose("seller_type", x), choose("owner", y)
            with st.expander("Engine and seating specifications"):
                def optional(col, unit):
                    value = examples[col].median()
                    return st.number_input(f"{FEATURE_NAMES[col]} ({unit})", min_value=0.,
                        value=float(value) if pd.notna(value) else 0., key=key+col) or np.nan
                engine = optional("engine_cc", "cc")
                power = optional("power_bhp", "bhp")
                seats = optional("seats", "0 = unknown")
            asking = st.number_input("Optional asking price (INR)", min_value=0., step=10000.,
                                     help="Enter zero to omit the comparison.", key=key+"asking")
            row = dict(zip(FEATURES, [name, brand, fuel, seller, transmission, owner,
                                     year, km, engine, power, seats]))
            signature = repr(tuple(row.items())) + repr(asking)
            if st.button("Estimate historical price", type="primary", use_container_width=True):
                features = prepare(pd.DataFrame([row]))
                model = bundle["pipeline"]
                price = float(model.predict(features)[0])
                sv = None
                if bundle.get("model_name") == "catboost":
                    sv = model.get_feature_importance(Pool(features, cat_features=CAT),
                                                       type="ShapValues", thread_count=2)[0]
                st.session_state["av_estimate"] = (signature, price, sv)
    with right:
        with st.container(border=True):
            st.markdown('<div class="av-kicker">MODEL OUTPUT</div>', unsafe_allow_html=True)
            st.markdown("#### Estimated historical value")
            st.caption(name.title())
            estimate = st.session_state.get("av_estimate")
            if estimate is None or estimate[0] != signature:
                st.markdown("""<div class="av-empty"><div class="av-empty-symbol">◎</div>
                    <strong>Your valuation appears here</strong>
                    <p>Complete the vehicle profile and select Estimate historical price.
                    You'll receive an estimate, uncertainty range and the factors behind it.</p></div>""",
                    unsafe_allow_html=True)
            else:
                _, price, sv = estimate
                r = float(bundle["radius"])
                lo, hi = max(0., price-r), price+r
                st.metric("Estimated price", money(price))
                st.markdown('<div class="av-range"><span></span></div>', unsafe_allow_html=True)
                x, y = st.columns(2)
                x.metric("Lower estimate", money(lo))
                y.metric("Upper estimate", money(hi))
                st.caption("Nominal 90% calibrated interval. Coverage is an empirical property across historical test groups, not a guarantee for this car.")
                if asking > 0 and price > 0:
                    gap = (asking / price - 1) * 100
                    st.metric("Asking price vs estimate", f"{gap:+.1f}%")
                    if asking < lo:
                        st.info("Asking price is below the model's historical interval.")
                    elif asking > hi:
                        st.info("Asking price is above the model's historical interval.")
                    else:
                        st.info("Asking price falls within the model's historical interval.")
                    st.caption("Not a buy/sell recommendation; condition, location and market date are unknown.")
                if km > examples.km_driven.max() or km < examples.km_driven.min() or year not in examples.year.values:
                    st.warning("Some inputs lie outside the observed range for this variant.")
                if sv is not None:
                    st.markdown("#### Why this price?")
                    shap = pd.DataFrame({"feature": [FEATURE_NAMES[x] for x in FEATURES],
                                         "contribution": sv[:-1]})
                    shap["magnitude"] = shap.contribution.abs()
                    base = alt.Chart(shap).mark_bar(cornerRadiusEnd=4).encode(
                        y=alt.Y("feature:N", sort=alt.SortField("magnitude", order="descending"), title=None),
                        x=alt.X("contribution:Q", title="Contribution (INR)"),
                        color=alt.condition("datum.contribution >= 0", alt.value(TEAL), alt.value("#C67742")),
                        tooltip=["feature:N", alt.Tooltip("contribution:Q", format=",.0f")])
                    display_chart(base, 275)
                    st.caption(f"Model base value: {money(sv[-1])}. Positive contributions raise the estimate; negative contributions lower it. SHAP is not causal.")
    st.divider()
    section("02 / COMPARABLES", "Similar vehicles",
            "Ranked using specifications, not price; selected from training data only.")
    matches = comparables(reference, row, k=5)
    if matches.empty:
        st.info("No training-set comparable vehicles for this brand.")
    else:
        x, y, z = st.columns(3)
        x.metric("Reference matches", len(matches))
        y.metric("Median comparable price", money(matches.price_inr.median()))
        z.metric("Match scope", str(matches.match_scope.iloc[0]).title())
        table = matches[["name", "year", "km_driven", "fuel", "transmission", "price_inr", "distance"]].copy()
        table["name"] = table.name.str.title()
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "name": "Vehicle", "year": st.column_config.NumberColumn("Year", format="%d"),
            "km_driven": st.column_config.NumberColumn("Distance (km)", format="localized"),
            "fuel": "Fuel", "transmission": "Transmission",
            "price_inr": st.column_config.NumberColumn("Recorded price (₹)", format="localized"),
            "distance": st.column_config.NumberColumn("Match distance", format="%.2f")})
        st.caption("Lower distance means a closer specification match. Historical references are not current listings.")

elif page == "Market explorer":
    section("01 / MARKET EXPLORER", "Explore the historical market",
            "Compare brand-year price distributions and the composition of the underlying dataset.")
    brands = sorted(df.brand.unique())
    selected_brands = st.multiselect("Compare brands", brands,
        default=[x for x in ["maruti", "hyundai", "toyota"] if x in brands] or brands[:2],
        format_func=str.title)
    if not selected_brands:
        st.info("Select one or more brands to explore.")
    else:
        selected = df[df.brand.isin(selected_brands)]
        try:
            agg, mix = (database_market(dsn, tuple(selected_brands)) if dsn else
                        (market_summary(selected), selected.groupby(["fuel", "transmission"]).size().reset_index(name="n")))
        except Exception:
            st.error("PostgreSQL analytical query failed.")
            st.stop()
        x, y, z = st.columns(3)
        x.metric("Selected records", f"{len(selected):,}")
        y.metric("Median recorded price", money(selected.price_inr.median()))
        z.metric("Manufacturing years", f"{int(selected.year.min())}–{int(selected.year.max())}")
        with st.container(border=True):
            st.markdown("#### Price by manufacturing year")
            if not agg.empty:
                colored = alt.Chart(agg)
                color = alt.Color("brand:N", title="Brand", scale=alt.Scale(range=PALETTE))
                line = colored.mark_line(point=True, strokeWidth=2.5).encode(
                    x=alt.X("year:O", title="Manufacturing year", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("median:Q", title="Median price (INR)", scale=alt.Scale(zero=False)),
                    color=color,
                    tooltip=["brand:N", "year:O", "n:Q", alt.Tooltip("median:Q", format=",.0f"),
                             alt.Tooltip("p25:Q", format=",.0f"), alt.Tooltip("p75:Q", format=",.0f")])
                display_chart(line, 340)
            else:
                st.info("No brand-year cells meet the minimum sample size of 10.")
            st.caption("Cross-sectional comparison, not longitudinal depreciation. Cells with fewer than 10 records are suppressed.")
        x, y = st.columns(2)
        with x:
            with st.container(border=True):
                st.markdown("#### Brand price distribution")
                summary = selected.groupby("brand").price_inr.agg(n="size", median="median",
                    p25=lambda s:s.quantile(.25), p75=lambda s:s.quantile(.75)).reset_index()
                base = alt.Chart(summary).encode(y=alt.Y("brand:N", sort="-x", title=None))
                ranges = base.mark_rule(size=7, color="#B7D8D8").encode(
                    x=alt.X("p25:Q", title="Price (INR)"), x2="p75:Q")
                dots = base.mark_point(filled=True, size=100, color=TEAL).encode(
                    x="median:Q", tooltip=["brand:N", "n:Q", alt.Tooltip("median:Q", format=",.0f")])
                display_chart(ranges + dots, 240)
                st.caption("Dot = median; range = middle 50% of observed prices.")
        with y:
            with st.container(border=True):
                st.markdown("#### Fuel & transmission mix")
                base = alt.Chart(mix).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("n:Q", title="Records"), y=alt.Y("fuel:N", title=None),
                    color=alt.Color("transmission:N", title="Transmission", scale=alt.Scale(range=PALETTE)),
                    tooltip=["fuel:N", "transmission:N", "n:Q"])
                display_chart(base, 240)
                st.caption("Dataset composition, not actual market share or demand.")
        with st.expander("View and download aggregate SQL results"):
            st.dataframe(agg, hide_index=True, use_container_width=True)
            st.download_button("Download brand-year summary", agg.to_csv(index=False),
                               "market_summary.csv", "text/csv")

else:
    section("01 / MODEL LAB", "Inside the model",
            "Evaluation, uncertainty and feature attribution on the historical dataset.")
    if metrics:
        x, y, z = st.columns(3)
        x.metric("Test R²", f"{metrics['test']['r2']:.3f}")
        y.metric("Test MAE", money(metrics["test"]["mae_inr"]))
        z.metric("Test row interval coverage", f"{100*metrics['interval']['test_row_coverage']:.2f}%")
        with st.container(border=True):
            st.markdown("#### Model benchmarking")
            cv = pd.DataFrame([{"model": MODEL_NAMES.get(k,k), "mae":v["mean"],
                                "selected":k==metrics["selected_model"]} for k,v in metrics["cv_mae_inr"].items()])
            display_chart(alt.Chart(cv).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("model:N", sort="x", title=None), x=alt.X("mae:Q", title="Cross-validation MAE (INR)"),
                color=alt.condition("datum.selected", alt.value(TEAL), alt.value("#A8BBCB")),
                tooltip=["model:N",alt.Tooltip("mae:Q",format=",.0f")]), 220)
            st.caption("Lower is better. Five-fold grouped cross-validation on the training partition.")
    else:
        st.info("Evaluation report unavailable for this snapshot.")
    x, y = st.columns(2)
    with x:
        with st.container(border=True):
            st.markdown("#### Global SHAP importance")
            rows = report("shap_importance", csv=True)
            if rows:
                f = pd.DataFrame(rows)
                f["feature"] = f.feature.map(lambda v: FEATURE_NAMES.get(v,v))
                display_chart(alt.Chart(f).mark_bar(color=TEAL, cornerRadiusEnd=3).encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("mean_abs_shap_inr:Q", title="Mean absolute contribution (INR)"),
                    tooltip=["feature:N",alt.Tooltip("mean_abs_shap_inr:Q",format=",.0f")]), 320)
            else:
                st.caption("SHAP report unavailable.")
    with y:
        with st.container(border=True):
            st.markdown("#### Error by brand")
            rows = report("brand_errors", csv=True)
            if rows:
                f = pd.DataFrame(rows)
                display_chart(alt.Chart(f).mark_bar(color="#4969B2", cornerRadiusEnd=3).encode(
                    y=alt.Y("brand:N", sort="-x", title=None), x=alt.X("mae_inr:Q", title="Test MAE (INR)"),
                    tooltip=["brand:N","count:Q",alt.Tooltip("mae_inr:Q",format=",.0f")]), 320)
                st.caption("Brands with at least 10 test records. Error varies by vehicle segment.")
            else:
                st.caption("Brand error report unavailable.")
    result = report("statistics")
    if result:
        with st.container(border=True):
            st.markdown("#### Statistical insight / transmission")
            x, y, z = st.columns(3)
            x.metric("Adjusted price association", f"{result['adjusted_geometric_price_difference_pct']:+.2f}%")
            lo, hi = result["ci95_pct"]
            y.metric("95% confidence interval", f"{lo:.2f}% – {hi:.2f}%")
            z.metric("p-value", f"{result['p_value']:.2e}")
            st.caption(result["limitations"])
    with st.expander("Methodology and limitations"):
        st.markdown("Grouped training, calibration and test partitions reduce duplicate leakage. "
                    "Model selection uses training-fold MAE. Group-calibrated conformal intervals "
                    "assume exchangeability. Historical records lack confirmed transaction dates, "
                    "condition and location. No current-market or causal claims are made.")

st.divider()
st.caption("AutoValue AI • Independent data science portfolio • Source: CarDekho historical dataset • "
           "Python / PostgreSQL / CatBoost / Streamlit")
