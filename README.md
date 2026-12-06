# Atrial fibrillation detection from heartbeat timing

Atrial fibrillation (AF) is the most common heart rhythm disorder and a major risk factor for stroke, and it is
often silent: people do not feel it. Wearables and home ECG devices can catch it, but only if software
reads their data. This project detects AF in 30-second windows using **only the times between
heartbeats (RR intervals)**, which ECG patches, chest straps and many smartwatches already provide,
and serves the model as a REST API.

```
regular rhythm:  |   |   |   |   |   |      intervals almost equal
AF:              |  |    | ||   |     | |   intervals irregular and unpredictable
```

**Result (patient-wise, 25 people never seen in training):** sensitivity **0.963**, specificity **0.965**,
F1 **0.953**, AUROC **0.994**, with LightGBM on 12 heart-rate-variability features.

## Data

[MIT-BIH Atrial Fibrillation Database](https://physionet.org/content/afdb/1.0.0/) (PhysioNet, Open Data
Commons Attribution License): 25 long-term ECG recordings, about 10 hours each, with rhythm labels by
cardiologists (`(N` normal, `(AFIB`, `(AFL` flutter, `(J` junctional). Only the annotation files are used,
a few MB: beat times from the database's automatic QRS detector (`.qrs`) and the rhythm labels (`.atr`).

- 29,875 windows of 30 s, 37.5% AF. A window is AF when more than half of its time is AF; flutter and
  junctional rhythm count as "not AF" (the usual AF-vs-rest setting for this database).
- 1.8% of windows contain a rhythm change; they keep their majority label.
- RR intervals outside 0.25-2.0 s are dropped as detector errors; windows with fewer than 10 beats are skipped.

## Method

1. **Features** ([features.py](features.py)): 12 measures of irregularity per window: heart rate, SDNN,
   RMSSD, normalised RMSSD, pNN50, coefficient of variation, IQR / median, median successive difference /
   median, turning-point ratio, Shannon entropy of the RR histogram, sample entropy and COSEn (coefficient
   of sample entropy, Lake & Moorman).
2. **Models** ([evaluate.py](evaluate.py)): a one-feature rule (normalised RMSSD > threshold, chosen before
   seeing results), logistic regression, LightGBM.
3. **Evaluation by patient:** 5-fold `StratifiedGroupKFold` by record, so all windows of one person are on
   the same side. The decision threshold is chosen inside the training records only (inner cross-validation,
   best F1) and applied unchanged to the test records. 95% intervals come from a bootstrap over records,
   because windows of the same person are not independent.

## Results

| Model | AUROC | Sensitivity | Specificity | PPV | F1 |
|---|---|---|---|---|---|
| Rule: normalised RMSSD > threshold | 0.904 | 0.907 (0.74-0.99) | 0.781 (0.68-0.86) | 0.713 (0.54-0.84) | 0.798 (0.66-0.88) |
| Logistic regression | 0.991 | 0.964 (0.94-0.99) | 0.957 (0.92-0.98) | 0.931 (0.86-0.97) | 0.948 (0.91-0.97) |
| **LightGBM** | **0.994** | **0.963** (0.92-0.99) | **0.965** (0.93-0.99) | **0.943** (0.88-0.98) | **0.953** (0.92-0.98) |

LightGBM and logistic regression are within each other's intervals: with good features, the model choice
matters little here. Both are far ahead of the single-feature rule, mainly on specificity (false alarms).

### Splitting by window instead of by patient inflates the result

| Same LightGBM, split by | AUROC | Sensitivity | Specificity | F1 |
|---|---|---|---|---|
| Record (honest) | 0.994 | 0.963 | 0.965 | 0.953 |
| Random windows (leaky) | 0.998 | 0.983 | 0.982 | 0.977 |

With a random split, neighbouring minutes of the same person land in training and test, and the model is
partly graded on people it already knows: missed AF drops from 3.7% to 1.7% and false alarms from 3.5% to
1.8%. Both error rates look about twice as good as they really are for a new patient.

### Which features matter

AUROC of each raw feature on its own (descriptive, all windows):

| COSEn | IQR ratio | pNN50 | MADSD ratio | CV | nRMSSD | SDNN | RMSSD | SampEn | Turning points | Heart rate | Shannon |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.985 | 0.964 | 0.962 | 0.954 | 0.920 | 0.904 | 0.884 | 0.867 | 0.779 | 0.773 | 0.770 | 0.741 |

Sample entropy alone is weak (0.779) but COSEn, the same entropy corrected for the tolerance r and the mean
interval, is the best single feature (0.985). SampEn uses r = 0.2 x the window's own SD, so small random
variation around a steady rhythm looks as unpredictable as AF; COSEn puts the scale back
([a unit test](tests/test_features.py) shows exactly this).

### Errors are concentrated in a few people

Of 649 false alarms, 71% come from 3 records (06995: 221, 08219: 143, 04015: 95); of 415 missed AF windows,
66% from 2 records (04936: 207, 05121: 67). Record 04936 also has the most atrial flutter in the database.
A likely explanation is AF with a fairly regular ventricular response, or frequent ectopic beats in the
false-alarm records, which timing alone cannot tell apart; checking it needs the ECG waveform (P waves or
fibrillatory waves). Full table: [results/results.md](results/results.md).

## API

```bash
uvicorn app:app --reload        # docs at http://127.0.0.1:8000/docs
```

`POST /predict`: one ~30 s window of RR intervals in milliseconds.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"rr_ms": [812, 640, 1015, 702, 930, 560, 1100, 690, 845, 720, 980, 610, 875, 1040, 655, 790, 905, 580, 1010, 700, 860, 640, 950, 730, 1070, 620, 830, 910, 670, 1005, 590, 880, 760, 940]}'
# {"af_probability": 0.9998, "af": true, "intervals_used": 34, "features": {...}}
```

`POST /burden`: beat times (seconds) of a longer recording; returns the decision for every 30 s window and
the **AF burden**, the share of time in AF, which is what long-term monitoring reports to a clinician.

The final model ([train.py](train.py)) is trained on all 25 records; its threshold is the best-F1 threshold
of the patient-wise out-of-fold predictions. The model file is small (1 MB) and committed in `models/`.

## How to run

```bash
pip install -r requirements.txt
python download.py          # PhysioNet annotations -> data/afdb (a few MB)
python build_dataset.py     # 30 s windows + features -> data/windows.csv
python evaluate.py          # patient-wise evaluation -> results/results.md
python train.py             # final model -> models/
python -m pytest -q         # unit tests (no data needed)
```

Docker: `docker build -t af-detection . && docker run --rm -p 8000:8000 af-detection`

## Limitations

- **25 people, one database.** The intervals are wide (sensitivity 0.92-0.99) and the result may not
  transfer to other devices or populations; the next step is testing on another database (for example the
  MIT-BIH Arrhythmia or the PhysioNet/CinC 2017 single-lead recordings) without retraining.
- **Beat times come from an automatic detector**, not audited beat by beat; some errors may be detector errors.
- **RR intervals only.** Flutter, ectopic beats and AF with regular conduction need the ECG waveform.
- **Not a medical device.** A research and portfolio project; a clinical tool would need clinical validation
  and regulatory approval.

## Files

| File | Purpose |
|---|---|
| `download.py` | Download the PhysioNet annotation files |
| `data.py` | Read records, cut 30 s windows, label them, clean RR intervals |
| `features.py` | The 12 irregularity features |
| `build_dataset.py` | Windows + features -> `data/windows.csv` |
| `evaluate.py` | Patient-wise cross-validation, leaky-split comparison, per-record errors |
| `train.py` | Final model and threshold -> `models/` |
| `app.py` | FastAPI: `/predict`, `/burden`, `/health` |
| `tests/` | Unit tests for features, windowing, metrics, the split and the API (run by GitHub Actions) |
