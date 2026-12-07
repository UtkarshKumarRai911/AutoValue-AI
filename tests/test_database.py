"""Real PostgreSQL integration test with synthetic data."""
import os
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from autovalue.benchmark import clean, split, prepare, FEATURES, CAT
from autovalue.database import seed, read_snapshot, sql_market_summary, sql_mix
from autovalue.market import market_summary

def test_native_snapshot_and_sql():
    dsn=os.getenv("TEST_DATABASE_URL")
    if not dsn: pytest.skip("Dedicated PostgreSQL test database required")
    raw=pd.DataFrame([dict(name="Maruti Swift",year=2015+i%3,selling_price=200000+i*1000,km_driven=i*1000,fuel="Petrol",seller_type="Individual",transmission="Manual",owner="First Owner",engine="1197 CC",max_power="82 bhp",seats=5) for i in range(60)])
    df,_=clean(raw); train,_,_=split(df)
    model=CatBoostRegressor(iterations=8,depth=3,cat_features=CAT,verbose=False,thread_count=2,allow_writing_files=False).fit(prepare(train),train.price_inr)
    bundle=dict(pipeline=model,radius=50000,features=FEATURES,model_name="catboost")
    assert seed(dsn,df,bundle,{"example":True})==60
    loaded,actual,reference,reports=read_snapshot(dsn)
    assert len(actual)==60 and set(reference.group_id)==set(train.group_id)
    assert reports=={"example":True}
    np.testing.assert_allclose(loaded["pipeline"].predict(prepare(actual)),model.predict(prepare(df)))
    pd.testing.assert_frame_equal(sql_market_summary(dsn,["maruti"]),market_summary(df),check_dtype=False)
    assert sql_mix(dsn,["maruti"]).n.sum()==60
    assert sql_market_summary(dsn,["nonexistent"]).empty
