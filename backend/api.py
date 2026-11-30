"""Serve only the locally generated, trusted pickle pipeline."""
from pathlib import Path
import hashlib, json, pickle
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
import sklearn
from kyc_core import Garden, ROOT, DATA, FEATURES, load_catalogue, recommend, robustness, record, annotate_support
for required in (DATA, *(ROOT/'models'/name for name in ('metadata.json','recommendation_pipeline.pkl','training_support.pkl'))):
    if not required.is_file():
        raise RuntimeError(f'Missing {required}. Restore the master catalogue and run .\\train.ps1 from the project root.')
META=json.loads((ROOT/'models/metadata.json').read_text())
if META['sklearn_version']!=sklearn.__version__:
    raise RuntimeError('scikit-learn version differs from training; install pinned dependencies or rerun notebooks.')
if META['dataset_sha256']!=hashlib.sha256(DATA.read_bytes()).hexdigest():
    raise RuntimeError('Catalogue changed; rerun all notebooks before serving.')
if META['features']!=FEATURES: raise RuntimeError('Feature schema changed; retrain.')
with open(ROOT/'models/recommendation_pipeline.pkl','rb') as f: PIPELINE=pickle.load(f)
with open(ROOT/'models/training_support.pkl','rb') as f: SUPPORT=pickle.load(f)
PLANTS=load_catalogue()
app=FastAPI(title='KYC Home Garden V3',version='3.0.0',description='Experimental ranking of provisional plant requirements. Synthetic rule labels, not measured success.')
@app.get('/health')
def health():
    return {'status':'ok','plants':len(PLANTS),'model':META['selected_model']}

@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'backend/index.html').read_text(encoding='utf-8')
@app.get('/metadata')
def metadata(): return {**META,'plant_count':len(PLANTS),'categories':sorted(PLANTS.category.unique()),'warning':'All recommendations are conditional; synthetic labels are not actual outcomes.'}
@app.get('/plants')
def plants(q:str='',category:str='all'):
    df=PLANTS
    if category!='all': df=df[df.category==category]
    if q: df=df[df[['common_name','scientific_name','plant_id']].apply(lambda col:col.str.contains(q,case=False,regex=False)).any(axis=1)]
    return [record(r) for _,r in df[['plant_id','common_name','scientific_name','category','confidence']].iterrows()]
@app.get('/plants/{plant_id}')
def plant(plant_id:str):
    df=PLANTS[PLANTS.plant_id==plant_id]
    if df.empty: raise HTTPException(404,'Unknown plant ID')
    return record(df.iloc[0])
@app.post('/recommend')
def rank(garden:Garden,limit:int=Query(10,ge=1,le=77)):
    if garden.category!='all' and garden.category not in set(PLANTS.category): raise HTTPException(422,'Unknown plant category')
    return annotate_support(garden,PLANTS,PIPELINE,recommend(garden,PLANTS,PIPELINE,limit),SUPPORT)
@app.post('/robustness')
def stability(garden:Garden,trials:int=Query(100,ge=1,le=200)):
    if garden.category!='all' and garden.category not in set(PLANTS.category): raise HTTPException(422,'Unknown plant category')
    return robustness(garden,PLANTS,PIPELINE,trials)
