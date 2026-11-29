from __future__ import annotations
import pandas as pd
import numpy as np

FEATURES = ["ticket_price_rs", "days_since_release", "star_rating", "show_hour",
            "screen_seats", "distance_to_metro_km", "language", "location"]
TARGET = "occupancy_pct"

def normalize_language(value):
    if pd.isna(value): return "unknown"
    s = str(value).strip().lower().replace(".", "")
    if s in {"hindi", "hin"}: return "hindi"
    if s in {"english", "eng"}: return "english"
    if s in {"regional", "reg"}: return "regional"
    return s

def clean_data(df: pd.DataFrame, training: bool = True) -> pd.DataFrame:
    """Clean MP090 records without using post-event leakage as a predictor."""
    out = df.copy()
    out = out.drop_duplicates().copy()
    if "ticket_price_rs" in out and "location" in out:
        mall = out["location"].astype(str).str.strip().str.lower().eq("mall")
        # Mall price entries are recorded in paise-like hundredths of rupees.
        out.loc[mall & (out["ticket_price_rs"] > 1000), "ticket_price_rs"] /= 100.0
    if "language" in out:
        out["language"] = out["language"].map(normalize_language)
    # A small number of target entries have an extra zero; repair before training.
    if training and TARGET in out:
        bad = out[TARGET] > 100
        out.loc[bad, TARGET] = out.loc[bad, TARGET] / 10.0
        out[TARGET] = out[TARGET].clip(0, 100)
    # tickets_scanned_pct is post-event and is intentionally not used by the model.
    return out

def model_frame(df: pd.DataFrame, training: bool = True):
    cleaned = clean_data(df, training=training)
    x = cleaned[FEATURES].copy()
    if training:
        y = cleaned[TARGET].astype(float)
        return x, y
    return x
