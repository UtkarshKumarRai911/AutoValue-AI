import numpy as np
import pandas as pd
import pytest
from autovalue.benchmark import clean, split, radius, prepare, pipeline
from sklearn.linear_model import Ridge


def sample():
    return pd.DataFrame([dict(name='Maruti Swift',year=2017,selling_price=200000+i*1000,km_driven=1000*i,fuel='Petrol',seller_type='Individual',transmission='Manual',owner='First Owner',engine='1197 CC',max_power='82 bhp',seats=5) for i in range(50)])


def test_clean_and_duplicate_groups():
    raw=sample(); change=raw.iloc[[0]].assign(selling_price=300000,owner='Second Owner')
    d,a=clean(pd.concat([raw,raw.iloc[[0]],change],ignore_index=True))
    assert len(d)==51 and a['normalized_duplicates_removed']==1
    assert d.group_id.nunique()==50 and d.engine_cc.iloc[0]==1197
    assert d.power_bhp.iloc[0]==82 and d.brand.iloc[0]=='maruti'


def test_split_groups_disjoint():
    d,_=clean(sample()); train,cal,test=split(d)
    sets=[set(x.group_id) for x in (train,cal,test)]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    assert len(train)+len(cal)+len(test)==len(d)


def test_radius_uses_group_maxima():
    assert radius([1,9,2,3,4,5],[0]*6,['a','a','b','c','d','e'],alpha=.2)==9
    with pytest.raises(ValueError): radius([1],[0],['a'])


def test_unseen_category():
    d,_=clean(sample()); x=prepare(d); model=pipeline(Ridge()).fit(x,d.price_inr)
    new=x.iloc[[0]].copy(); new['name']='unseen model'
    assert np.isfinite(model.predict(new)).all()
