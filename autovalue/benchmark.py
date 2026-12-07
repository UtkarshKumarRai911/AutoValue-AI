"""Reproducible benchmark for CarDekho v3, with grouped validation."""
import argparse, json, math
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT=['name','brand','fuel','seller_type','transmission','owner']
NUM=['year','km_driven','engine_cc','power_bhp','seats']
FEATURES=CAT+NUM
TARGET='price_inr'
SEED=42

def clean(raw):
    d=pd.DataFrame(index=raw.index)
    for c in CAT:
        if c!='brand': d[c]=raw[c].astype('string').str.strip().str.lower().str.replace(r'\s+',' ',regex=True).fillna('unknown').replace('','unknown')
    d['brand']=d.name.str.split().str[0]
    for c in ['year','km_driven','seats']: d[c]=pd.to_numeric(raw[c],errors='coerce')
    for c,source,unit in [('engine_cc','engine','cc'),('power_bhp','max_power','bhp')]:
        d[c]=pd.to_numeric(raw[source].astype('string').str.extract(rf'^\s*(\d+(?:\.\d+)?)\s*{unit}\s*$',flags=2,expand=False),errors='coerce')
    d[TARGET]=pd.to_numeric(raw.selling_price,errors='coerce')
    d=d.replace([np.inf,-np.inf],np.nan)
    for c,limit in [('seats',20),('engine_cc',10000),('power_bhp',2000)]: d[c]=d[c].where(d[c].gt(0)&d[c].le(limit))
    valid=d.name.ne('unknown')&d.year.between(1950,2026)&d.year.mod(1).eq(0)&d.km_driven.ge(0)&d[TARGET].gt(0)
    d=d.loc[valid.fillna(False),FEATURES+[TARGET]]; n=len(d)
    d=d.drop_duplicates().reset_index(drop=True)
    d['year']=d.year.astype(int)
    d['group_id']=pd.util.hash_pandas_object(d[['name','year','km_driven']],index=False).astype(str)
    audit={'raw_rows':len(raw),'raw_exact_duplicates':int(raw.duplicated().sum()),'invalid_rows_removed':len(raw)-n,'normalized_duplicates_removed':n-len(d),'clean_rows':len(d),'groups':int(d.group_id.nunique()),'year_min':int(d.year.min()),'year_max':int(d.year.max()),'missing':{k:int(v) for k,v in d.isna().sum().items()}}
    return d,audit

def split(d):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(d,groups=d.group_id)); rem=d.iloc[a]
    i,j=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED+1).split(rem,groups=rem.group_id))
    return rem.iloc[i],rem.iloc[j],d.iloc[b]

def prepare(d):
    x=d[FEATURES].copy()
    for c in CAT: x[c]=x[c].astype('string').fillna('unknown').astype(str)
    for c in NUM: x[c]=pd.to_numeric(x[c],errors='coerce').astype(float)
    return x

def pipeline(model):
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),NUM),('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=3),CAT)])
    return make_pipeline(pre,model)

def metrics(y,p):
    return {'mae_inr':float(mean_absolute_error(y,p)),'rmse_inr':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p))}

def radius(y,p,groups,alpha=.1):
    maxima=pd.DataFrame({'e':np.abs(np.asarray(y)-np.asarray(p)),'g':np.asarray(groups)}).groupby('g').e.max().sort_values().to_numpy()
    k=math.ceil((len(maxima)+1)*(1-alpha))
    if not 1<=k<=len(maxima): raise ValueError('Insufficient calibration groups')
    return float(maxima[k-1])

def run(raw,output):
    d,audit=clean(raw); output.mkdir(parents=True,exist_ok=True)
    Path('data/processed').mkdir(parents=True,exist_ok=True); d.to_csv('data/processed/cars.csv',index=False)
    train,cal,test=split(d); x,y=prepare(train),train[TARGET]
    assert not set(train.group_id)&set(test.group_id) and not set(train.group_id)&set(cal.group_id) and not set(cal.group_id)&set(test.group_id)
    models={'median':pipeline(DummyRegressor(strategy='median')),'ridge_log':pipeline(TransformedTargetRegressor(regressor=Ridge(alpha=10),func=np.log1p,inverse_func=np.expm1)),'random_forest':pipeline(RandomForestRegressor(n_estimators=100,min_samples_leaf=2,random_state=SEED,n_jobs=2)),'catboost':CatBoostRegressor(iterations=450,depth=6,learning_rate=.08,loss_function='MAE',cat_features=CAT,random_seed=SEED,thread_count=2,verbose=False,allow_writing_files=False)}
    scores={}
    for name,model in models.items():
        vals=np.array([mean_absolute_error(y.iloc[j],deepcopy(model).fit(x.iloc[i],y.iloc[i]).predict(x.iloc[j])) for i,j in GroupKFold(5).split(x,y,groups=train.group_id)])
        scores[name]={'mean':float(vals.mean()),'std':float(vals.std())}; print(name,scores[name],flush=True)
    winner=min(scores,key=lambda n:scores[n]['mean']); model=models[winner].fit(x,y)
    r=radius(cal[TARGET],model.predict(prepare(cal)),cal.group_id); p=model.predict(prepare(test)); lo=np.maximum(0,p-r); hi=p+r
    covered=(test[TARGET].to_numpy()>=lo)&(test[TARGET].to_numpy()<=hi)
    group_coverage=pd.DataFrame({'g':test.group_id.to_numpy(),'ok':covered}).groupby('g').ok.all().mean()
    report={'audit':audit,'selected_model':winner,'cv_mae_inr':scores,'partition_rows':{n:len(v) for n,v in [('train',train),('calibration',cal),('test',test)]},'partition_groups':{n:int(v.group_id.nunique()) for n,v in [('train',train),('calibration',cal),('test',test)]},'test':metrics(test[TARGET],p),'test_median_baseline':metrics(test[TARGET],np.full(len(test),y.median())),'interval':{'nominal_group_coverage':.9,'radius_inr':r,'test_row_coverage':float(covered.mean()),'test_group_coverage':float(group_coverage),'mean_width_inr':float(np.mean(hi-lo))}}
    errors=test[['brand',TARGET]].copy(); errors['prediction_inr']=p; errors['absolute_error_inr']=np.abs(test[TARGET]-p)
    errors.groupby('brand').absolute_error_inr.agg(['count','mean']).query('count >= 10').rename(columns={'mean':'mae_inr'}).to_csv(output/'brand_errors.csv')
    if winner=='catboost':
        shap=model.get_feature_importance(Pool(prepare(test),cat_features=CAT),type='ShapValues',thread_count=2)
        pd.DataFrame({'feature':FEATURES,'mean_abs_shap_inr':np.abs(shap[:,:-1]).mean(axis=0)}).sort_values('mean_abs_shap_inr',ascending=False).to_csv(output/'shap_importance.csv',index=False)
    (output/'metrics.json').write_text(json.dumps(report,indent=2)); joblib.dump({'pipeline':model,'radius':r,'features':FEATURES,'model_name':winner},output/'model.joblib'); print(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('csv',type=Path); p.add_argument('--output',type=Path,default=Path('artifacts')); a=p.parse_args(); run(pd.read_csv(a.csv),a.output)
