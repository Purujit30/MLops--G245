from pathlib import Path
import joblib, pandas as pd, logging, json
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

MODEL_PATH=Path(__file__).resolve().parents[1]/'models'/'model.joblib'
model=joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
logger=logging.getLogger('mp090')
handler=logging.StreamHandler(__import__('sys').stdout); handler.setFormatter(logging.Formatter('%(message)s'))
if not logger.handlers: logger.addHandler(handler)
logger.setLevel(logging.INFO)
app=FastAPI(title='MP090 Cinema Occupancy API',version='1.0')

class PredictRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    ticket_price_rs: float
    days_since_release: int
    star_rating: float
    show_hour: int
    screen_seats: int=Field(...,ge=40)
    distance_to_metro_km: float=Field(...,le=8.5)
    language: str
    location: str

@app.get('/health')
def health(): return {'status':'ok'}

@app.post('/predict')
def predict(request: PredictRequest):
    if model is None: raise RuntimeError('Model not found. Run training first.')
    X=pd.DataFrame([request.model_dump()])
    value=float(model.predict(X)[0])
    logger.info(json.dumps({'event':'prediction','prediction':round(value,3)}))
    return {'prediction':value}
