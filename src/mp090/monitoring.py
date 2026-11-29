from __future__ import annotations
import numpy as np, pandas as pd, joblib, json, os, yaml, mlflow, hashlib
from sklearn.metrics import mean_absolute_error
from .data_cleaning import model_frame, clean_data, FEATURES
from .train import make_pipeline, MODEL_NAME, TRACKING_URI
from sklearn.ensemble import ExtraTreesRegressor

def psi(expected, actual, bins=10):
    expected=np.asarray(expected,dtype=float); actual=np.asarray(actual,dtype=float)
    edges=np.unique(np.quantile(expected,np.linspace(0,1,bins+1)))
    if len(edges)<3: edges=np.linspace(np.nanmin(expected),np.nanmax(expected)+1e-9,bins+1)
    edges[0],edges[-1]=-np.inf,np.inf
    e=np.histogram(expected,bins=edges)[0]/len(expected); a=np.histogram(actual,bins=edges)[0]/len(actual)
    e=np.clip(e,1e-6,None); a=np.clip(a,1e-6,None)
    return float(np.sum((a-e)*np.log(a/e)))

def main():
    train=pd.read_csv('data/raw/train.csv'); later=pd.read_csv('data/raw/later.csv')
    v1=joblib.load('models/v1_model.joblib')
    ct=clean_data(train); cl=clean_data(later)
    numeric=['ticket_price_rs','days_since_release','star_rating','show_hour','screen_seats','distance_to_metro_km']
    drift={c:psi(ct[c],cl[c]) for c in numeric}
    Xlater,ylater=model_frame(later,True); pred=v1.predict(Xlater)
    group_mae={g:float(mean_absolute_error(ylater[later.location==g],pred[later.location==g])) for g in sorted(later.location.unique())}
    ordered=later.sort_values('date').reset_index(drop=True); cut=int(len(ordered)*.7)
    first,last=ordered.iloc[:cut],ordered.iloc[cut:]
    Xfirst,yfirst=model_frame(first,True); Xlast,ylast=model_frame(last,True)
    Xtrain,ytrain=model_frame(train,True)
    Xcombined=pd.concat([Xtrain,Xfirst],ignore_index=True); ycombined=pd.concat([ytrain,yfirst],ignore_index=True)
    v2=make_pipeline(ExtraTreesRegressor(n_estimators=500,min_samples_leaf=2,random_state=42,n_jobs=-1))
    v2.fit(Xcombined,ycombined)
    mae1=float(mean_absolute_error(ylast,v1.predict(Xlast))); mae2=float(mean_absolute_error(ylast,v2.predict(Xlast)))
    decision='promote' if mae2 <= mae1*0.85 else 'keep'
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment('MP090-Cinema-Occupancy')
    with mlflow.start_run(run_name='v2_retrained') as run2:
        data_sha=hashlib.sha256(open('data/raw/train.csv','rb').read()).hexdigest()
        mlflow.log_params({'model':'ExtraTreesRegressor_v2','training_rows':int(len(Xcombined)),'data_sha256':data_sha})
        mlflow.log_metric('mae_check', mae2)
        mlflow.sklearn.log_model(v2, artifact_path='model', serialization_format='cloudpickle')
        v2_run_id=run2.info.run_id
    client=mlflow.tracking.MlflowClient()
    version2=client.create_model_version(name=MODEL_NAME, source=f'runs:/{v2_run_id}/model', run_id=v2_run_id)
    if decision=='promote':
        joblib.dump(v2,'models/model.joblib')
        client.set_registered_model_alias(MODEL_NAME,'champion',version2.version)
    report={'psi':drift,'most_drifted_feature':max(drift,key=drift.get),'mae_by_group':group_mae,
            'worst_served_group':max(group_mae,key=group_mae.get),'mae_v1_on_check':mae1,'mae_v2_on_check':mae2,'decision':decision}
    os.makedirs('reports',exist_ok=True)
    with open('reports/monitoring.json','w') as f: json.dump(report,f,indent=2)
    # Update supplied findings file without changing key structure.
    path='reports/findings.yaml'
    data=yaml.safe_load(open(path))
    for k,v in drift.items(): data['monitoring']['psi'][k]=v
    data['monitoring'].update({k:report[k] for k in ['most_drifted_feature','mae_by_group','worst_served_group','mae_v1_on_check','mae_v2_on_check','decision']})
    if decision=='promote': data['tracking']['champion_version']=int(version2.version)
    yaml.safe_dump(data,open(path,'w'),sort_keys=False)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
