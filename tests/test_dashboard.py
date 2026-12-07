"""AppTest against synthetic fixtures, never using or distributing source data."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from streamlit.testing.v1 import AppTest
from autovalue.benchmark import clean, pipeline, prepare, split, FEATURES

APP=Path(__file__).resolve().parents[1]/'dashboard'/'app.py'


def test_dashboard_missing_artifacts(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    app=AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.warning


def test_dashboard_prediction(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw=pd.DataFrame([dict(name=f"{brand} example",year=2015+i%4,selling_price=200000+5000*i,km_driven=1000*i,fuel='Petrol',seller_type='Individual',transmission='Manual',owner='First Owner',engine='1197 CC',max_power='82 bhp',seats=5) for i,brand in enumerate(['maruti','hyundai']*30)])
    d,_=clean(raw)
    Path('data/processed').mkdir(parents=True); Path('artifacts').mkdir()
    d.to_csv('data/processed/cars.csv',index=False)
    train,_,_=split(d)
    model=pipeline(DummyRegressor(strategy='median')).fit(prepare(train),train.price_inr)
    joblib.dump(dict(pipeline=model,radius=50000,features=FEATURES,model_name='median'), 'artifacts/model.joblib')
    app=AppTest.from_file(str(APP),default_timeout=20).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any(m.label=='Estimated price' for m in app.metric)
    app.radio[0].set_value("Market explorer").run()
    assert not app.exception
    assert any(m.label=="Selected records" for m in app.metric)
    app.radio[0].set_value("Model lab").run()
    assert not app.exception
