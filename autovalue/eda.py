"""Descriptive market analysis; not a causal or longitudinal depreciation study."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def run(df, output):
    output.mkdir(parents=True, exist_ok=True)
    df.groupby("brand").price_inr.agg(["count","median","mean"]).sort_values("count", ascending=False).to_csv(output/"brand_summary.csv")
    df.groupby(["year","fuel"]).price_inr.agg(["count","median"]).to_csv(output/"year_fuel_summary.csv")
    fig, ax = plt.subplots(figsize=(8,5))
    ax.hist(df.price_inr, bins=60)
    ax.set(xlabel="Recorded price (INR)", ylabel="Listings", title="Historical price distribution")
    fig.tight_layout()
    fig.savefig(output/"price_distribution.png", dpi=160)
    plt.close(fig)
    year = df.groupby("year").price_inr.agg(["count","median"]).query("count >= 10")
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(year.index, year["median"], marker="o")
    ax.set(xlabel="Manufacturing year", ylabel="Median recorded price (INR)", title="Cross-sectional price by model year")
    fig.tight_layout()
    fig.savefig(output/"year_price.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/cars.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/eda"))
    args=parser.parse_args()
    run(pd.read_csv(args.data), args.output)
