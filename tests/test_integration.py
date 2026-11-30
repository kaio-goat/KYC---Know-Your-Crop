from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from main import app
import pytest

client=TestClient(app)
EXAMPLE={'N':90,'P':42,'K':43,'temperature':20.88,'humidity':82,'ph':6.5,'rainfall':203}

def test_pages_and_docs():
    for url, text in [('/', 'Find the right crop'),('/field-crops','Field crop recommendation'),('/home-garden','Home Garden V3')]:
        r=client.get(url); assert r.status_code==200 and text in r.text
    paths=client.get('/openapi.json').json()['paths']
    assert '/api/field/predict' in paths and '/api/garden/recommend' in paths
    assert client.get('/assets/site.css').status_code==200
    assert client.get('/assets/field.js').status_code==200
    assert client.get('/health').json()['garden']['plants']==77
    assert len(client.get('/api/field/metadata').json()['classes'])==22

@pytest.mark.parametrize('model',['naive_bayes','random_forest'])
def test_field_prediction(model):
    r=client.post('/api/field/predict',json={**EXAMPLE,'model_name':model}); assert r.status_code==200
    j=r.json(); assert j['recommended_crop']=='rice' and j['selected_model']==model
    assert len(j['top_predictions'])==3 and all(0<=x['probability']<=100 for x in j['top_predictions'])
    assert client.post('/predict',json={**EXAMPLE,'model_name':model}).json()==j

def test_validation():
    assert client.post('/api/field/predict',json={**EXAMPLE,'humidity':101}).status_code==422
    assert client.post('/api/field/predict',json={**EXAMPLE,'model_name':'invalid'}).status_code==400
    assert client.post('/api/garden/recommend',json={'diameter_cm':5,'depth_cm':5,'volume_l':12}).status_code==422

def test_garden_endpoints():
    assert client.get('/api/garden/plants?q=tomato').json()
    assert client.get('/api/garden/plants/tomato').status_code==200
    assert client.get('/api/garden/metadata').json()['plant_count']==77
    assert client.post('/api/garden/robustness?trials=5',json={}).status_code==200

def test_parallel_requests():
    def field():
        with TestClient(app) as c: return c.post('/api/field/predict',json=EXAMPLE)
    def garden():
        with TestClient(app) as c: return c.post('/api/garden/recommend',json={})
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.submit(field),pool.submit(garden)
        a,b=a.result(),b.result()
    assert a.status_code==b.status_code==200
    assert a.json()['recommended_crop']=='rice' and b.json()['matches']
