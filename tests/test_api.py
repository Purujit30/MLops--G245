from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)

def test_health():
    assert client.get('/health').json()=={'status':'ok'}

def test_screen_seats_validation():
    payload={'ticket_price_rs':200,'days_since_release':10,'star_rating':4.0,'show_hour':18,'screen_seats':20,'distance_to_metro_km':2.0,'language':'hindi','location':'Mall'}
    assert client.post('/predict',json=payload).status_code==422

def test_distance_validation():
    payload={'ticket_price_rs':200,'days_since_release':10,'star_rating':4.0,'show_hour':18,'screen_seats':200,'distance_to_metro_km':9.0,'language':'hindi','location':'Mall'}
    assert client.post('/predict',json=payload).status_code==422
