from fastapi.testclient import TestClient
import pandas as pd
import numpy as np
from pydantic import ValidationError
import pytest
from kyc_core import Garden, DATA, ROOT, FEATURES, load_catalogue, make_features, hard_fail, synthetic_labels, recommend, robustness
from backend.api import app, PIPELINE, PLANTS
client=TestClient(app)
def test_catalogue():
    assert len(PLANTS)==77 and PLANTS.plant_id.is_unique
    assert len(pd.read_csv(DATA).columns)==53
    assert PLANTS.confidence.eq('low').all()
def test_profile_split():
    d=pd.read_csv(ROOT/'datasets/training_data.csv')
    assert len(d)==34650 and d.groupby('profile_id').split.nunique().max()==1
    assert d.label_source.eq('synthetic_rule_teacher').all()
def test_pipeline_schema():
    x=make_features(Garden(),PLANTS)
    assert list(x)==FEATURES and list(PIPELINE.feature_names_in_)==FEATURES
    pred=PIPELINE.predict_proba(x)
    assert np.isfinite(pred).all() and np.allclose(pred.sum(axis=1),1)
def test_geometry():
    with pytest.raises(ValidationError): Garden(diameter_cm=5,depth_cm=5,volume_l=12)
    assert client.post('/recommend',json={'diameter_cm':5,'depth_cm':5,'volume_l':12}).status_code==422
def test_feasibility_and_safety():
    g=Garden(); result=recommend(g,PLANTS,PIPELINE,77)
    assert result['matches'] and all(r['status']=='conditional' for r in result['matches'])
    ids=set(r['plant_id'] for r in result['matches']); fail=hard_fail(make_features(g,PLANTS)).any(axis=1)
    assert ids.isdisjoint(set(PLANTS.loc[fail,'plant_id']))
    child=recommend(Garden(child_safe_only=True),PLANTS,PIPELINE,77)
    assert not child['matches']
    pet=recommend(Garden(location='indoor',sunlight_hours=0,pet_safe_only=True),PLANTS,PIPELINE,77)
    for r in pet['matches']: assert PLANTS.loc[PLANTS.plant_id==r['plant_id'],'toxicity_pets'].iloc[0]=='non_toxic_cats_dogs'
def test_indirect_light():
    p=PLANTS[PLANTS.plant_id=='spider_plant']; x=make_features(Garden(location='indoor',sunlight_hours=0,indirect_light=True),p)
    assert np.isnan(x.light_margin_hours.iloc[0]) and x.light_type_match.iloc[0]==1
    x=make_features(Garden(location='indoor',sunlight_hours=0,indirect_light=False),p)
    assert x.light_type_match.iloc[0]==0
def test_apis():
    assert client.get('/').status_code==200
    assert 'Home Garden V3' in client.get('/').text
    assert client.get('/metadata').json()['plant_count']==77
    assert client.get('/plants?q=tomato').json()
    assert client.get('/plants/tomato').status_code==200
    assert client.get('/plants/not-a-plant').status_code==404
    r=client.post('/recommend',json={'category':'vegetable'}); assert r.status_code==200
    assert all('training_support_distance' in x and 'outside_synthetic_support' in x for x in r.json()['matches'])
    assert client.post('/recommend',json={'category':'nonsense'}).status_code==422
def test_robustness():
    r=client.post('/robustness?trials=5',json={'category':'vegetable'}); assert r.status_code==200
    j=r.json(); assert j['valid_trials']+j['invalid_geometry_trials']==5
    assert 0<=j['top1_retention']<=1
    assert j==client.post('/robustness?trials=5',json={'category':'vegetable'}).json()

def test_local_artifacts():
    import pickle
    from backend.api import META
    x = make_features(Garden(), PLANTS)
    for name in ('logistic_regression', 'knn', 'decision_tree', 'random_forest', 'gradient_boosting'):
        with (ROOT / 'models' / f'{name}.pkl').open('rb') as stream:
            model = pickle.load(stream)
        scores = model.predict_proba(x)
        assert np.isfinite(scores).all()
        if name == META['selected_model']:
            np.testing.assert_allclose(scores, PIPELINE.predict_proba(x))
    assert client.get('/health').json()['status'] == 'ok'

def test_initialization_and_missing_ph(tmp_path):
    from kyc_core import initialize_directories
    initialize_directories(tmp_path)
    data = tmp_path / 'datasets' / 'plants_master.csv'
    data.write_text('keep')
    initialize_directories(tmp_path)
    assert data.read_text() == 'keep'
    assert make_features(Garden(ph=None), PLANTS).ph_margin.isna().all()

def test_invalid_catalogue_and_exact_duplicates(tmp_path):
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    filename = tmp_path / 'catalogue.csv'
    pd.concat([data, data.iloc[:1]]).to_csv(filename, index=False)
    assert len(load_catalogue(filename)) == len(data)
    data.loc[0, 'ph_min'] = 'invalid'
    data.to_csv(filename, index=False)
    with pytest.raises(ValueError, match='ph_min'):
        load_catalogue(filename)

def test_extreme_conditions_and_rank_order():
    result = client.post('/recommend', json={'temperature_c':55, 'ph':0}).json()
    scores = [row['score'] for row in result['matches']]
    assert scores == sorted(scores, reverse=True)
    assert all(any('temperature' in w for w in row['warnings']) for row in result['matches'])
