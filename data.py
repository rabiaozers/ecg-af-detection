"""Read the MIT-BIH Atrial Fibrillation Database annotations and cut them into labelled windows.

Only annotations are used: the beat times (.qrs, from an automatic QRS detector) and the rhythm labels
(.atr, by cardiologists). A window is AF when most of its time is annotated "(AFIB"; atrial flutter,
junctional rhythm and normal rhythm are all "not AF", the usual AF-vs-rest setting for this database.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "afdb"
WINDOW_SECONDS = 30.0
MIN_BEATS = 10            # a 30 s window with fewer beats is a detector gap, not a heart rate
RR_MIN, RR_MAX = 0.25, 2.0  # seconds; outside this range an interval is a missed or extra detection


@dataclass
class Record:
    name: str
    beats: np.ndarray            # beat times in seconds
    rhythm_starts: np.ndarray    # start time of each rhythm episode, seconds
    rhythm_labels: list          # "(N", "(AFIB", "(AFL", "(J"
    end: float                   # end of the record, seconds


def records():
    return (DATA / "RECORDS").read_text().split()


def load_record(name, data=DATA):
    import wfdb

    def read(extension):        # wfdb 6 renamed rdann(name, ext) to read_annotations(name, annotator=ext)
        if hasattr(wfdb, "read_annotations"):
            return wfdb.read_annotations(str(data / name), annotator=extension)
        return wfdb.rdann(str(data / name), extension)

    rhythm, beats = read("atr"), read("qrs")
    fs = float(rhythm.fs)
    header = wfdb.rdheader(str(data / name))
    beat_times = np.asarray(beats.sample, dtype=float) / fs
    # two records have no signal file, so their header length is 0: the last beat ends them
    end = header.sig_len / fs if header.sig_len else float(beat_times[-1])
    return Record(name, beat_times, np.asarray(rhythm.sample, dtype=float) / fs,
                  [note.strip().rstrip("\x00") for note in rhythm.aux_note], end)


def af_fraction(record, start, stop):
    """Share of [start, stop) annotated as AF."""
    edges = list(record.rhythm_starts) + [record.end]
    af = 0.0
    for i, label in enumerate(record.rhythm_labels):
        lo, hi = max(start, edges[i]), min(stop, edges[i + 1])
        if hi > lo and label == "(AFIB":
            af += hi - lo
    return af / (stop - start)


def clean_rr(beat_times):
    """RR intervals in seconds, without the ones a detector error made impossible."""
    rr = np.diff(beat_times)
    return rr[(rr >= RR_MIN) & (rr <= RR_MAX)]


def windows(record, seconds=WINDOW_SECONDS):
    """Yield (start, rr, af_fraction) for each full, non-overlapping window that has enough beats.
    Windows before the first rhythm label are skipped: their rhythm is unknown."""
    start = record.rhythm_starts[0] if len(record.rhythm_starts) else 0.0
    while start + seconds <= record.end:
        stop = start + seconds
        inside = record.beats[(record.beats >= start) & (record.beats < stop)]
        rr = clean_rr(inside)
        if len(rr) + 1 >= MIN_BEATS:
            yield start, rr, af_fraction(record, start, stop)
        start = stop
