import pandas as pd
import pytest
from autovalue.market import comparables, market_summary


def fixture():
    return pd.DataFrame([dict(brand='maruti',name='swift' if i<4 else 'alto',year=2015+i,km_driven=20000+1000*i,engine_cc=1200,power_bhp=80,seats=5,fuel='petrol',transmission='manual',owner='first',price_inr=300000+i*10000,group_id=str(i)) for i in range(6)])


def test_comparables_same_variant_exclusion_and_target_independence():
    df=fixture(); query=df.iloc[0].to_dict(); a=comparables(df,query,k=3,exclude_group='0')
    assert a.group_id.tolist()==['1','2','3']
    assert a.match_scope.eq('same variant').all()
    shuffled=df.assign(price_inr=df.price_inr.iloc[::-1].to_numpy())
    assert comparables(shuffled,query,k=3,exclude_group='0').group_id.tolist()==a.group_id.tolist()


def test_brand_fallback_and_unique_groups():
    df=fixture(); df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
    a=comparables(df,df.iloc[0],k=5)
    assert len(a)==5 and a.group_id.is_unique and a.match_scope.eq('same brand').all()
    assert comparables(df,{'brand':'unknown'},k=5).empty
    with pytest.raises(ValueError): comparables(df,df.iloc[0],k=0)


def test_summary_suppresses_small_cells():
    df=fixture(); assert market_summary(df,min_count=2).empty
    a=market_summary(df,min_count=1)
    assert len(a)==6 and a.n.eq(1).all()
