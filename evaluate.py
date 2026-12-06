"""Patient-wise evaluation of AF detectors on 30 s windows -> results/results.md.

Every window of a record stays on one side of every split (StratifiedGroupKFold by record), so a model
is always tested on people it has never seen. The decision threshold is chosen inside the training
records only (inner cross-validation, best F1) and then applied unchanged to the test records.
The same model is also scored with an ordinary random split of the windows, to show how much a split
that ignores the patient inflates the result.
    python evaluate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import NAMES

ROOT = Path(__file__).parent
SEED = 0
N_BOOT = 1000


class FeatureThreshold:
    """The simplest detector: one feature, one threshold (here: normalised RMSSD)."""

    def __init__(self, feature="nrmssd"):
        self.feature = feature

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        score = X[self.feature].to_numpy()
        return np.column_stack([-score, score])


def make_models():
    return {
        "Rule: normalised RMSSD > threshold": lambda: FeatureThreshold("nrmssd"),
        "Logistic regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                     LogisticRegression(max_iter=2000)),
        "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                           random_state=SEED, verbose=-1),
    }


def scores(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "f1": f1}


def best_threshold(y, p):
    """Threshold with the best F1 on (y, p)."""
    candidates = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    f1 = [scores(y, (p > t).astype(int))["f1"] for t in candidates]
    return float(candidates[int(np.nanargmax(f1))])


def splitter(grouped, n):
    if grouped:
        return StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED)


def cross_validate(make, X, y, groups, grouped=True):
    """Out-of-fold probabilities and decisions; thresholds chosen inside each training fold."""
    prob, pred, fold = np.zeros(len(y)), np.zeros(len(y), dtype=int), np.zeros(len(y), dtype=int)
    outer = splitter(grouped, 5).split(X, y, groups) if grouped else splitter(False, 5).split(X, y)
    for k, (train, test) in enumerate(outer):
        inner = np.zeros(len(train))
        isplit = (splitter(True, 4).split(X.iloc[train], y[train], groups[train]) if grouped
                  else splitter(False, 4).split(X.iloc[train], y[train]))
        for itrain, ival in isplit:
            model = make().fit(X.iloc[train[itrain]], y[train[itrain]])
            inner[ival] = model.predict_proba(X.iloc[train[ival]])[:, 1]
        threshold = best_threshold(y[train], inner)
        model = make().fit(X.iloc[train], y[train])
        prob[test] = model.predict_proba(X.iloc[test])[:, 1]
        pred[test] = (prob[test] > threshold).astype(int)
        fold[test] = k
    return prob, pred, fold


def record_bootstrap(y, pred, groups, n=N_BOOT):
    """95% intervals from resampling whole records: windows of one person are not independent."""
    rng = np.random.default_rng(SEED)
    names = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in names}
    samples = []
    for _ in range(n):
        rows = np.concatenate([index[g] for g in rng.choice(names, size=len(names), replace=True)])
        samples.append(scores(y[rows], pred[rows]))
    table = pd.DataFrame(samples)
    return {k: (np.nanpercentile(table[k], 2.5), np.nanpercentile(table[k], 97.5)) for k in table}


def fmt(value, interval=None):
    return f"{value:.3f}" + (f" ({interval[0]:.2f}-{interval[1]:.2f})" if interval else "")


if __name__ == "__main__":
    windows = pd.read_csv(ROOT / "data" / "windows.csv", dtype={"record": str})
    X, y, groups = windows[NAMES], windows["label"].to_numpy(), windows["record"].to_numpy()
    n_af_records = windows.groupby("record")["label"].max().sum()
    lines = [f"{len(windows)} windows of 30 s from {windows['record'].nunique()} records "
             f"({y.mean():.1%} AF; {n_af_records} records contain AF).", ""]

    lines += ["## Patient-wise cross-validation (no record in both training and test)", "",
              "95% intervals: bootstrap over records.", "",
              "| Model | AUROC | Sensitivity | Specificity | PPV | F1 |", "|---|---|---|---|---|---|"]
    out_of_fold = {}
    for name, make in make_models().items():
        prob, pred, fold = cross_validate(make, X, y, groups, grouped=True)
        out_of_fold[name] = (prob, pred)
        s, ci = scores(y, pred), record_bootstrap(y, pred, groups)
        lines.append(f"| {name} | {roc_auc_score(y, prob):.3f} | {fmt(s['sensitivity'], ci['sensitivity'])} | "
                     f"{fmt(s['specificity'], ci['specificity'])} | {fmt(s['ppv'], ci['ppv'])} | {fmt(s['f1'], ci['f1'])} |")
        print(lines[-1], flush=True)

    lines += ["", "## The same LightGBM with a random split of windows (ignores the patient)", "",
              "| Split | AUROC | Sensitivity | Specificity | F1 |", "|---|---|---|---|---|"]
    for label, grouped in (("By record (honest)", True), ("Random windows (leaky)", False)):
        prob, pred, _ = cross_validate(make_models()["LightGBM"], X, y, groups, grouped=grouped)
        s = scores(y, pred)
        lines.append(f"| {label} | {roc_auc_score(y, prob):.3f} | {s['sensitivity']:.3f} | {s['specificity']:.3f} | {s['f1']:.3f} |")
        print(lines[-1], flush=True)

    lines += ["", "## Each feature alone (AUROC of the raw value)", "", "| Feature | AUROC |", "|---|---|"]
    single = {f: roc_auc_score(y, windows[f].fillna(windows[f].median())) for f in NAMES}
    for f, auc in sorted(single.items(), key=lambda kv: -abs(kv[1] - 0.5)):
        lines.append(f"| {f} | {auc:.3f} |")

    prob, pred = out_of_fold["LightGBM"]
    per_record = []
    for record, part in windows.assign(prob=prob, pred=pred).groupby("record"):
        s = scores(part["label"].to_numpy(), part["pred"].to_numpy())
        per_record.append({"record": record, "windows": len(part), "af_share": part["label"].mean(),
                           "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                           "false_alarms": int(((part["pred"] == 1) & (part["label"] == 0)).sum()),
                           "missed_af": int(((part["pred"] == 0) & (part["label"] == 1)).sum())})
    per_record = pd.DataFrame(per_record)
    lines += ["", "## LightGBM per record (patient-wise)", "", per_record.to_markdown(index=False, floatfmt=".3f")]

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    per_record.to_csv(out / "per_record.csv", index=False)
    print(f"\nsaved -> {out / 'results.md'}")
