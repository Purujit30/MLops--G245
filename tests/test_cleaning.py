import pandas as pd
from src.mp090.data_cleaning import clean_data, model_frame

def test_mall_price_unit_is_corrected():
    df=pd.DataFrame({'ticket_price_rs':[25000.0],'location':['Mall'],'language':['eng.'],'occupancy_pct':[80.0]})
    out=clean_data(df)
    assert out.ticket_price_rs.iloc[0]==250.0

def test_language_variants_normalized():
    df=pd.DataFrame({'ticket_price_rs':[250.0,250.0],'location':['Mall','Mall'],'language':[' eng. ','ENGLISH'],'occupancy_pct':[80.,70.]})
    out=clean_data(df)
    assert out.language.tolist()==['english','english']

def test_target_extra_zero_fixed():
    df=pd.DataFrame({'ticket_price_rs':[250.0],'location':['Mall'],'language':['hindi'],'occupancy_pct':[850.0]})
    out=clean_data(df)
    assert out.occupancy_pct.iloc[0]==85.0
