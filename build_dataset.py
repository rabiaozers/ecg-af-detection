"""Cut every record into 30 s windows and compute their features -> data/windows.csv.
    python build_dataset.py
"""
import pandas as pd

from data import DATA, load_record, records, windows
from features import features

AF_MAJORITY = 0.5   # a window is AF when more than half of its time is annotated AF

if __name__ == "__main__":
    rows = []
    for name in records():
        record = load_record(name)
        for start, rr, fraction in windows(record):
            rows.append({"record": name, "start": round(start, 2), "beats": len(rr) + 1,
                         "af_fraction": round(fraction, 3), "label": int(fraction > AF_MAJORITY), **features(rr)})
        print(name, sum(r["record"] == name for r in rows), "windows", flush=True)
    table = pd.DataFrame(rows)
    out = DATA.parent / "windows.csv"
    table.to_csv(out, index=False)
    mixed = ((table["af_fraction"] > 0) & (table["af_fraction"] < 1)).mean()
    print(f"{len(table)} windows, {table['label'].mean():.1%} AF, {mixed:.1%} mixed (contain a rhythm change) -> {out}")
