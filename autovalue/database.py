"""Transactional PostgreSQL snapshot, native CatBoost serialization and SQL analytics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb
from catboost import CatBoostRegressor
from autovalue.benchmark import FEATURES, TARGET, split

COLUMNS = FEATURES + [TARGET, "group_id"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS av_snapshot (
    id integer PRIMARY KEY CHECK(id=1), model bytea NOT NULL,
    model_sha256 text NOT NULL, radius double precision NOT NULL CHECK(radius>=0),
    reports jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS av_vehicles (
    ordinal integer PRIMARY KEY, name text NOT NULL, brand text NOT NULL,
    fuel text, seller_type text, transmission text, owner text,
    year integer NOT NULL, km_driven double precision NOT NULL,
    engine_cc double precision, power_bhp double precision, seats double precision,
    price_inr double precision NOT NULL CHECK(price_inr>0), group_id text NOT NULL,
    partition_name text NOT NULL CHECK(partition_name IN ('train','calibration','test'))
);
CREATE INDEX IF NOT EXISTS av_vehicles_brand_year ON av_vehicles(brand,year);
CREATE INDEX IF NOT EXISTS av_vehicles_partition_brand ON av_vehicles(partition_name,brand);
"""

def native_bytes(model):
    with TemporaryDirectory() as folder:
        p=Path(folder)/"model.cbm"; model.save_model(str(p),format="cbm")
        return p.read_bytes()

def native_model(blob):
    with TemporaryDirectory() as folder:
        p=Path(folder)/"model.cbm"; p.write_bytes(blob)
        model=CatBoostRegressor(); model.load_model(str(p),format="cbm")
        return model

def seed(dsn, df, bundle, reports):
    if bundle.get("model_name")!="catboost" or list(bundle["features"])!=FEATURES:
        raise ValueError("The hosted snapshot requires the selected CatBoost benchmark bundle")
    df=df.reset_index(drop=True)
    train,cal,test=split(df)
    parts={idx:label for label,frame in [("train",train),("calibration",cal),("test",test)] for idx in frame.index}
    if reports.get("metrics",{}).get("partition_rows") not in (None,{"train":len(train),"calibration":len(cal),"test":len(test)}):
        raise ValueError("Metrics do not match snapshot partition sizes")
    blob=native_bytes(bundle["pipeline"])
    with psycopg.connect(dsn,connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
            cur.execute("TRUNCATE av_vehicles, av_snapshot")
            with cur.copy("COPY av_vehicles (ordinal,"+",".join(COLUMNS)+",partition_name) FROM STDIN") as copy:
                for idx, row in enumerate(df[COLUMNS].itertuples(index=False,name=None)):
                    copy.write_row((idx,*[None if pd.isna(v) else v for v in row],parts[idx]))
            cur.execute("INSERT INTO av_snapshot VALUES (1,%s,%s,%s,%s)",
                        (blob,hashlib.sha256(blob).hexdigest(),float(bundle["radius"]),Jsonb(reports)))
    return len(df)

def frame(cur):
    return pd.DataFrame(cur.fetchall(),columns=[d.name for d in cur.description])

def read_snapshot(dsn):
    with psycopg.connect(dsn,connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cur.execute("SELECT model,model_sha256,radius,reports FROM av_snapshot WHERE id=1")
            item=cur.fetchone()
            if item is None: raise ValueError("Snapshot missing")
            blob,checksum,radius,reports=item
            cur.execute("SELECT "+",".join(COLUMNS)+",partition_name FROM av_vehicles ORDER BY ordinal")
            df=frame(cur)
    blob=bytes(blob)
    if hashlib.sha256(blob).hexdigest()!=checksum or df.empty: raise ValueError("Invalid snapshot")
    reference=df.loc[df.partition_name.eq("train"),COLUMNS].copy()
    bundle={"pipeline":native_model(blob),"radius":radius,"features":FEATURES,"model_name":"catboost"}
    return bundle,df[COLUMNS],reference,reports

def sql_market_summary(dsn, brands, min_count=10):
    with psycopg.connect(dsn,connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute("""SELECT brand,year,COUNT(*) AS n,
            percentile_cont(.5) WITHIN GROUP (ORDER BY price_inr) AS median,
            percentile_cont(.25) WITHIN GROUP (ORDER BY price_inr) AS p25,
            percentile_cont(.75) WITHIN GROUP (ORDER BY price_inr) AS p75
            FROM av_vehicles WHERE brand = ANY(%s) GROUP BY brand,year
            HAVING COUNT(*) >= %s ORDER BY brand,year""",(list(brands),min_count))
        return frame(cur)

def sql_mix(dsn, brands):
    with psycopg.connect(dsn,connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute("""SELECT fuel,transmission,COUNT(*) AS n FROM av_vehicles
            WHERE brand = ANY(%s) GROUP BY fuel,transmission ORDER BY fuel,transmission""",(list(brands),))
        return frame(cur)

def read_reports(folder):
    reports={}
    for key in ("metrics","statistics"):
        p=folder/(key+".json")
        if p.exists(): reports[key]=json.loads(p.read_text())
    for key in ("shap_importance","brand_errors"):
        p=folder/(key+".csv")
        if p.exists(): reports[key]=json.loads(pd.read_csv(p).to_json(orient="records"))
    return reports

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,default=Path("data/processed/cars.csv"))
    p.add_argument("--artifacts",type=Path,default=Path("artifacts")); args=p.parse_args()
    dsn=os.environ.get("DATABASE_URL")
    if not dsn: p.error("Set DATABASE_URL privately in the environment")
    # Load only artifacts generated locally by the benchmark.
    bundle=joblib.load(args.artifacts/"model.joblib")
    count=seed(dsn,pd.read_csv(args.data,dtype={"group_id":str}),bundle,read_reports(args.artifacts))
    print(f"Seeded {count:,} historical records and native CatBoost snapshot")

if __name__=="__main__": main()
