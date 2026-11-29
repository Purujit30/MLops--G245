import pandas as pd, joblib
from .data_cleaning import model_frame

def main():
    raw=pd.read_csv('data/raw/holdout_features.csv')
    X=model_frame(raw,training=False)
    model=joblib.load('models/model.joblib')
    pred=model.predict(X)
    out=pd.DataFrame({'record_id':raw['record_id'],'prediction':pred})
    out.to_csv('predictions/holdout_predictions.csv',index=False)
    print('Wrote',len(out),'predictions')
if __name__=='__main__': main()
