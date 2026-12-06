import numpy as np
import pandas as pd

from evaluate import best_threshold, scores, splitter


def test_scores():
    y = np.array([1, 1, 0, 0, 0])
    pred = np.array([1, 0, 1, 0, 0])
    s = scores(y, pred)
    assert s["sensitivity"] == 0.5 and s["specificity"] == 2 / 3 and s["ppv"] == 0.5 and s["f1"] == 0.5


def test_best_threshold_separates_clean_classes():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)])
    t = best_threshold(y, p)
    assert scores(y, (p > t).astype(int))["f1"] == 1.0


def test_grouped_split_never_shares_a_record():
    groups = np.repeat([f"r{i}" for i in range(10)], 20)
    y = np.tile([0, 1], 100)
    X = pd.DataFrame({"a": np.arange(200)})
    for train, test in splitter(True, 5).split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
