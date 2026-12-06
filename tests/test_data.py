import numpy as np

from data import Record, af_fraction, clean_rr, windows


def make_record():
    # 0-60 s normal, 60-120 s AF, beats every 0.8 s
    return Record("x", np.arange(0, 120, 0.8), np.array([0.0, 60.0]), ["(N", "(AFIB"], 120.0)


def test_af_fraction():
    record = make_record()
    assert af_fraction(record, 0, 30) == 0.0
    assert af_fraction(record, 60, 90) == 1.0
    assert abs(af_fraction(record, 45, 75) - 0.5) < 1e-9


def test_windows_are_full_and_non_overlapping():
    starts = [s for s, _, _ in windows(make_record())]
    assert starts == [0.0, 30.0, 60.0, 90.0]


def test_windows_skip_time_before_first_rhythm_label():
    record = Record("x", np.arange(0, 120, 0.8), np.array([30.0]), ["(N"], 120.0)
    assert [s for s, _, _ in windows(record)] == [30.0, 60.0, 90.0]


def test_window_with_too_few_beats_is_dropped():
    record = Record("x", np.array([0.0, 1.0, 2.0, 50.0, 51.0]), np.array([0.0]), ["(N"], 60.0)
    assert list(windows(record)) == []


def test_clean_rr_drops_impossible_intervals():
    beats = np.array([0.0, 0.8, 0.85, 1.65, 4.0, 4.8])     # 0.05 s: extra detection, 2.35 s: missed beats
    assert np.allclose(clean_rr(beats), [0.8, 0.8, 0.8])
