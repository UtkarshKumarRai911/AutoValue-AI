"""Normalize CarDekho v3 records; preserve an auditable cleaning summary."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "price_inr"
CAT = ["name", "brand", "fuel", "seller_type", "transmission", "owner"]
NUM = ["year", "km_driven", "engine_cc", "power_bhp", "seats"]
FEATURES = CAT + NUM
GROUP = ["name", "year", "km_driven", "fuel", "transmission", "owner", "seller_type"]
REQUIRED = ["name", "year", "selling_price", "km_driven", "fuel",
            "seller_type", "transmission", "owner", "engine", "max_power", "seats"]

def text_col(s):
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower().replace("", pd.NA)

def numeric(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)

def parse_unit(s, unit):
    pattern = rf"^\s*([0-9]+(?:\.[0-9]+)?)\s*{unit}\s*$"
    return numeric(s.astype("string").str.extract(pattern, flags=2, expand=False))

def clean(raw):
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = pd.DataFrame(index=raw.index)
    for col in ["name", "fuel", "seller_type", "transmission", "owner"]:
        out[col] = text_col(raw[col])
    out["brand"] = out["name"].str.split().str[0]
    for col in ["year", "km_driven", "seats"]:
        out[col] = numeric(raw[col])
    out[TARGET] = numeric(raw["selling_price"])
    out["engine_cc"] = parse_unit(raw["engine"], "cc")
    out["power_bhp"] = parse_unit(raw["max_power"], "bhp")
    # Mixed mileage units (km/l and km/kg) and free-text torque are intentionally excluded from v1.
    for col, upper in [("engine_cc", 10000), ("power_bhp", 2000), ("seats", 20)]:
        out[col] = out[col].where(out[col].gt(0) & out[col].le(upper))
    valid = (out["name"].notna() & out["year"].between(1950, 2026)
             & out["year"].mod(1).eq(0) & out["km_driven"].ge(0)
             & out[TARGET].gt(0))
    out = out.loc[valid.fillna(False), FEATURES + [TARGET]]
    valid_rows = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    # Stable identifier independent of price prevents conflicting near-duplicate listings
    # from entering different partitions. No assumption that each group is a unique VIN.
    out["group_id"] = pd.util.hash_pandas_object(out[GROUP], index=False).astype(str)
    audit = {"raw_rows": len(raw), "invalid_rows_removed": len(raw)-valid_rows,
             "duplicate_rows_removed": valid_rows-len(out), "clean_rows": len(out),
             "groups": int(out.group_id.nunique()),
             "missing_by_column": {k:int(v) for k,v in out.isna().sum().items()}}
    return out, audit

def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/processed/cars.csv"))
    a = p.parse_args()
    df, audit = clean(pd.read_csv(a.csv))
    if df.empty:
        raise ValueError("No usable records")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    a.output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
