"""REST API for the AF detector.

POST /predict   one 30 s window of RR intervals (ms)        -> AF probability and decision
POST /burden    beat times of a longer recording (seconds)   -> decision per 30 s window and AF burden
    uvicorn app:app --reload        (docs at http://127.0.0.1:8000/docs)
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data import MIN_BEATS, RR_MAX, RR_MIN, WINDOW_SECONDS, clean_rr
from features import features

MODELS = Path(os.getenv("MODEL_DIR", Path(__file__).parent / "models"))

app = FastAPI(title="AF detection from RR intervals")
_model, _config = None, None


def model():
    global _model, _config
    if _model is None:
        _model = joblib.load(MODELS / "af_lightgbm.joblib")
        _config = json.loads((MODELS / "config.json").read_text())
    return _model, _config


class Window(BaseModel):
    rr_ms: list[float] = Field(..., min_length=MIN_BEATS - 1, max_length=400,
                               description="RR intervals of one ~30 s window, in milliseconds")


class Recording(BaseModel):
    beat_times_s: list[float] = Field(..., min_length=MIN_BEATS, description="beat (R peak) times in seconds")


def classify(rr_seconds):
    rr = np.asarray(rr_seconds, dtype=float)
    rr = rr[(rr >= RR_MIN) & (rr <= RR_MAX)]
    if len(rr) + 1 < MIN_BEATS:
        return None
    m, config = model()
    values = features(rr)
    p = float(m.predict_proba(pd.DataFrame([values])[config["features"]])[0, 1])
    return {"af_probability": round(p, 4), "af": p > config["threshold"], "intervals_used": int(len(rr)),
            "features": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in values.items()}}


@app.get("/health")
def health():
    _, config = model()
    return {"status": "ok", "threshold": config["threshold"]}


@app.post("/predict")
def predict(window: Window):
    result = classify(np.asarray(window.rr_ms) / 1000.0)
    if result is None:
        raise HTTPException(422, f"fewer than {MIN_BEATS - 1} plausible RR intervals ({RR_MIN}-{RR_MAX} s)")
    return result


@app.post("/burden")
def burden(recording: Recording):
    beats = np.sort(np.asarray(recording.beat_times_s, dtype=float))
    out, start = [], beats[0]
    while start + WINDOW_SECONDS <= beats[-1]:
        inside = beats[(beats >= start) & (beats < start + WINDOW_SECONDS)]
        result = classify(clean_rr(inside)) if len(inside) >= MIN_BEATS else None
        if result is not None:
            out.append({"start_s": round(float(start), 2), "af_probability": result["af_probability"], "af": result["af"]})
        start += WINDOW_SECONDS
    if not out:
        raise HTTPException(422, "no 30 s window with enough beats")
    return {"windows": out, "af_burden": round(sum(w["af"] for w in out) / len(out), 4), "windows_analysed": len(out)}
