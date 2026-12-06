"""Train the final LightGBM on all records and pick its threshold -> models/.

The threshold is the best-F1 threshold of patient-wise out-of-fold probabilities (as in evaluate.py),
so it was never chosen on windows the deciding model had seen.
    python train.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from evaluate import best_threshold, cross_validate, make_models
from features import NAMES

ROOT = Path(__file__).parent

if __name__ == "__main__":
    windows = pd.read_csv(ROOT / "data" / "windows.csv", dtype={"record": str})
    X, y, groups = windows[NAMES], windows["label"].to_numpy(), windows["record"].to_numpy()
    make = make_models()["LightGBM"]
    prob, _, _ = cross_validate(make, X, y, groups, grouped=True)
    threshold = best_threshold(y, prob)
    model = make().fit(X, y)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(model, out / "af_lightgbm.joblib")
    (out / "config.json").write_text(json.dumps({"threshold": round(threshold, 4), "features": NAMES,
                                                 "window_seconds": 30, "trained_on_windows": len(y)}, indent=2))
    print(f"threshold {threshold:.4f} -> {out}")
