import numpy as np

from features import NAMES, features, sample_entropy, shannon_entropy, turning_point_ratio

rng = np.random.default_rng(0)
REGULAR = 0.8 + rng.normal(0, 0.01, 40)          # 75 bpm, tiny variation
IRREGULAR = rng.uniform(0.4, 1.2, 40)            # AF-like: unpredictable intervals


def test_all_features_present_and_finite():
    values = features(REGULAR)
    assert list(values) == NAMES
    assert all(np.isfinite(v) for v in values.values())


def test_irregular_rhythm_scores_higher_on_irregularity_features():
    regular, irregular = features(REGULAR), features(IRREGULAR)
    for name in ("nrmssd", "pnn50", "cv", "iqr_ratio", "madsd_ratio", "cosen"):
        assert irregular[name] > regular[name], name


def test_sample_entropy_is_scale_free_but_cosen_is_not():
    # SampEn uses r = 0.2 * SD, so tiny white noise around a steady rhythm looks as unpredictable as AF;
    # COSEn adds ln(2r) - ln(mean RR) and separates them. This is why COSEn is the stronger feature.
    regular, irregular = features(REGULAR), features(IRREGULAR)
    assert abs(regular["sampen"] - irregular["sampen"]) < 0.5
    assert irregular["cosen"] - regular["cosen"] > 2


def test_heart_rate():
    assert abs(features(np.full(30, 0.75))["mean_hr"] - 80.0) < 1e-9


def test_turning_points():
    assert turning_point_ratio([1, 2, 3, 4, 5]) == 0.0
    assert turning_point_ratio([1, 3, 1, 3, 1]) == 1.0


def test_shannon_entropy():
    assert shannon_entropy(np.full(20, 0.8)) == 0.0
    assert abs(shannon_entropy(np.arange(16.0), bins=16) - 4.0) < 1e-9   # 16 equal bins: log2(16)


def test_sample_entropy_constant_series_is_undefined():
    assert np.isnan(sample_entropy(np.full(30, 0.8)))


def test_sample_entropy_periodic_is_low():
    periodic = np.tile([0.7, 0.9], 20)
    assert sample_entropy(periodic) < 0.1
