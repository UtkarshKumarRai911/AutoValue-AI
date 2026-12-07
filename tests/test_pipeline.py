import numpy as np
import pandas as pd
import pytest
from autovalue.data import clean
from autovalue.train import split, conformal_radius, pipeline, prepare
from sklearn.linear_model import Ridge

def raw_row(**kwargs):
    return dict(name=" Maruti Swift  VXI ", year=2017, selling_price=450000, km_driven=45000,
                fuel="Petrol", seller_type="Individual", transmission="Manual", owner="First Owner",
                engine="1197 CC", max_power="82 bhp", seats=5, **kwargs)

def test_clean_and_group():
    row=raw_row()
    raw=pd.DataFrame([row,row,{**row,"selling_price":420000},{**row,"selling_price":-1}])
    clean_df,audit=clean(raw)
    assert len(clean_df)==2 and audit["duplicate_rows_removed"]==1
    assert audit["invalid_rows_removed"]==1
    assert clean_df.group_id.nunique()==1
    assert clean_df.engine_cc.iloc[0]==1197
    assert clean_df.power_bhp.iloc[0]==82
    assert clean_df.brand.iloc[0]=="maruti"

def test_invalid_units():
    frame,_=clean(pd.DataFrame([{**raw_row(),"engine":"1.2 L","max_power":"bhp"}]))
    assert pd.isna(frame.engine_cc.iloc[0])
    assert pd.isna(frame.power_bhp.iloc[0])

def test_disjoint_group_split():
    df,_=clean(pd.DataFrame([{**raw_row(),"km_driven":1000*i,"selling_price":100000+i*1000}
                              for i in range(50)]))
    train,cal,test=split(df)
    groups=[set(x.group_id) for x in (train,cal,test)]
    assert all(not groups[i]&groups[j] for i in range(3) for j in range(i+1,3))
    assert len(train)+len(cal)+len(test)==len(df)

def test_conformal():
    assert conformal_radius(np.arange(1,11), np.zeros(10), alpha=.2)==9
    with pytest.raises(ValueError):
        conformal_radius([1],[0],alpha=.1)

def test_pipeline_handles_unseen_category():
    df,_=clean(pd.DataFrame([{**raw_row(),"km_driven":1000*i,"selling_price":100000+i*1000} for i in range(15)]))
    model=pipeline(Ridge()).fit(prepare(df),df.price_inr)
    unknown=df.iloc[:1].copy()
    unknown["name"]="unseen vehicle"
    assert np.isfinite(model.predict(prepare(unknown))).all()
