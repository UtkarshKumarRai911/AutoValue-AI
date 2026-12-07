"""Adjusted associations, not causal estimates; clustered standard errors."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

def analyze(d):
    cols=['price_inr','year','km_driven','engine_cc','power_bhp','seats','brand','fuel','owner','seller_type','transmission','group_id']
    x=d[cols].dropna().copy()
    x=x[x.transmission.isin(['automatic','manual'])].copy()
    x['automatic']=(x.transmission=='automatic').astype(int)
    x['log_price']=np.log(x.price_inr)
    x['log_km']=np.log1p(x.km_driven)
    x['year_centered']=x.year-2015
    x['log_engine']=np.log(x.engine_cc)
    x['log_power']=np.log(x.power_bhp)
    formula='log_price ~ automatic + year_centered + log_km + log_engine + log_power + seats + C(brand) + C(fuel) + C(owner) + C(seller_type)'
    fit=smf.ols(formula,x).fit(cov_type='cluster',cov_kwds={'groups':x.group_id})
    coef=float(fit.params['automatic']); lo,hi=fit.conf_int().loc['automatic']
    return {'question':'Adjusted association of automatic transmission with recorded price','rows':len(x),'groups':int(x.group_id.nunique()),'excluded_rows':len(d)-len(x),'formula':formula,'automatic_rows':int(x.automatic.sum()),'manual_rows':int((1-x.automatic).sum()),'adjusted_geometric_price_difference_pct':float(100*np.expm1(coef)),'ci95_pct':[float(100*np.expm1(lo)),float(100*np.expm1(hi))],'p_value':float(fit.pvalues['automatic']),'r2_log_price':float(fit.rsquared),'limitations':'Cross-sectional observational analysis; unmeasured condition, location, variant and listing date may confound estimates. Complete-case analysis; inference assumes independent groups.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/processed/cars.csv')); p.add_argument('--output',type=Path,default=Path('artifacts/statistics.json')); a=p.parse_args()
    result=analyze(pd.read_csv(a.data,dtype={'group_id':str})); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
