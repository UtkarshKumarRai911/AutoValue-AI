"""Synthetic rows for PostgreSQL CI; no real dataset is required."""
from pathlib import Path
import pandas as pd
from autovalue.benchmark import clean

if __name__=='__main__':
    rows=[dict(name='Maruti Swift',year=2015+i%3,selling_price=200000+i*1000,km_driven=i*1000,fuel='Petrol',seller_type='Individual',transmission='Manual',owner='First Owner',engine='1197 CC',max_power='82 bhp',seats=5) for i in range(60)]
    df,_=clean(pd.DataFrame(rows))
    Path('data/processed').mkdir(parents=True,exist_ok=True)
    df.to_csv('data/processed/cars.csv',index=False)
