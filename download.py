"""Download the MIT-BIH Atrial Fibrillation Database (PhysioNet) annotation files.

Only the header (.hea), rhythm (.atr) and beat (.qrs, .qrsc) annotations are needed: the features are
computed from the times between heartbeats (RR intervals), not from the raw ECG signal. A few MB in total.
Data: https://physionet.org/content/afdb/1.0.0/ (Open Data Commons Attribution License v1.0).
"""
import pathlib
import urllib.error
import urllib.request

BASE = "https://physionet.org/files/afdb/1.0.0/"
OUT = pathlib.Path(__file__).parent / "data" / "afdb"


def get(name):
    path = OUT / name
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        with urllib.request.urlopen(BASE + name, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    path.write_bytes(data)
    return True


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    get("RECORDS")
    records = (OUT / "RECORDS").read_text().split()
    for record in records:
        found = [ext for ext in ("hea", "atr", "qrs", "qrsc") if get(f"{record}.{ext}")]
        print(record, found, flush=True)
    print(f"{len(records)} records -> {OUT}")
