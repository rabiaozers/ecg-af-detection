import numpy as np
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
rng = np.random.default_rng(1)


def test_regular_rhythm_is_not_af():
    rr = (800 + rng.normal(0, 10, 38)).tolist()
    body = client.post("/predict", json={"rr_ms": rr}).json()
    assert body["af"] is False and body["af_probability"] < 0.5


def test_irregular_rhythm_is_af():
    rr = rng.uniform(400, 1100, 45).tolist()
    body = client.post("/predict", json={"rr_ms": rr}).json()
    assert body["af"] is True


def test_too_few_intervals_rejected():
    assert client.post("/predict", json={"rr_ms": [800, 810]}).status_code == 422


def test_burden_of_half_af_recording():
    regular = np.cumsum(800 + rng.normal(0, 10, 300)) / 1000            # ~4 min regular
    irregular = regular[-1] + np.cumsum(rng.uniform(0.4, 1.1, 320))     # ~4 min irregular
    body = client.post("/burden", json={"beat_times_s": np.concatenate([regular, irregular]).tolist()}).json()
    assert 0.3 < body["af_burden"] < 0.7
