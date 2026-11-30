"""Rebuild the two original serving classifiers with the shared environment."""
from pathlib import Path
import hashlib, json, pickle, platform
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'Crop_recommendation.csv'
MODEL_DIR = ROOT / 'backend' / 'models'
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
FILENAMES = {'naive_bayes':'NBClassifier.pkl','random_forest':'RandomForest.pkl'}

def train():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df['label']
    if not np.isfinite(X.to_numpy()).all() or y.isna().any():
        raise ValueError('Invalid field crop data')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=2, stratify=y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results=[]
    for name, model in {'naive_bayes':GaussianNB(), 'random_forest':RandomForestClassifier(n_estimators=20, random_state=0)}.items():
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        path=MODEL_DIR/FILENAMES[name]
        with path.open('wb') as f: pickle.dump(model,f,protocol=4)
        with path.open('rb') as f: restored=pickle.load(f)
        np.testing.assert_array_equal(pred, restored.predict(X_test))
        np.testing.assert_allclose(model.predict_proba(X_test),restored.predict_proba(X_test))
        results.append({'model':name,'test_accuracy':float(accuracy_score(y_test,pred)),'test_macro_f1':float(f1_score(y_test,pred,average='macro'))})
    meta={'sklearn_version':sklearn.__version__,'python_version':platform.python_version(),'features':FEATURES,'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'rows':len(df),'classes':sorted(y.unique().tolist()),'train_rows':len(X_train),'test_rows':len(X_test),'metrics':results,'limitations':'Dataset holdout performance; not independent field validation.'}
    (MODEL_DIR/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (ROOT/'results').mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(ROOT/'results'/'model_comparison.csv',index=False)
    print(json.dumps(meta,indent=2))
    return meta

if __name__=='__main__': train()
