"""Heart-rate-variability features of one window of RR intervals.

In atrial fibrillation the atria do not contract in order, so the ventricles beat at irregular,
unpredictable intervals. Every feature here measures that irregularity in a different way, and all of
them are scaled by the mean interval where that matters, so a fast heart rate alone does not look like AF.
"""
import numpy as np

NAMES = ["mean_hr", "sdnn", "rmssd", "nrmssd", "pnn50", "cv", "iqr_ratio", "madsd_ratio",
         "turning_points", "shannon", "sampen", "cosen"]


def sample_entropy(x, m=2, r=None):
    """-ln(A/B): B pairs of m-point stretches that stay within r of each other, A of (m+1)-point ones.
    Regular series repeat themselves (low value); AF does not (high value). NaN when undefined."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= m + 1:
        return float("nan")
    r = 0.2 * x.std() if r is None else r
    if r <= 1e-12:                                  # constant series (std is ~1e-17 in floating point)
        return float("nan")

    def pairs(length):
        t = np.lib.stride_tricks.sliding_window_view(x, length)[: n - m]
        distance = np.abs(t[:, None, :] - t[None, :, :]).max(axis=2)
        return (np.triu(distance <= r, k=1)).sum()

    b, a = pairs(m), pairs(m + 1)
    if b == 0:
        return float("nan")
    # No (m+1)-point match at all is common in a 30 s window of AF; counting one match instead of
    # zero gives the largest value the window can support rather than infinity.
    return float(-np.log(max(a, 1) / b))


def turning_point_ratio(x):
    """Share of interior points that are a local peak or valley; random series: about 2/3."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return float("nan")
    middle, left, right = x[1:-1], x[:-2], x[2:]
    turns = ((middle > left) & (middle > right)) | ((middle < left) & (middle < right))
    return float(turns.mean())


def shannon_entropy(x, bins=16):
    """Entropy (bits) of the RR histogram: one sharp peak for a regular rhythm, spread out for AF."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0
    counts, _ = np.histogram(x, bins=bins)
    p = counts[counts > 0] / len(x)
    return float(-(p * np.log2(p)).sum())


def features(rr):
    """Dict of NAMES for one window; rr in seconds."""
    rr = np.asarray(rr, dtype=float)
    diff = np.diff(rr)
    mean, median = rr.mean(), np.median(rr)
    sdnn = rr.std(ddof=1) if len(rr) > 1 else 0.0
    rmssd = float(np.sqrt(np.mean(diff ** 2))) if len(diff) else 0.0
    q75, q25 = np.percentile(rr, [75, 25])
    sampen = sample_entropy(rr)
    r = 0.2 * rr.std()
    return {
        "mean_hr": 60.0 / mean,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "nrmssd": rmssd / mean,
        "pnn50": float(np.mean(np.abs(diff) > 0.05)) if len(diff) else 0.0,
        "cv": sdnn / mean,
        "iqr_ratio": (q75 - q25) / median,
        "madsd_ratio": float(np.median(np.abs(diff))) / median if len(diff) else 0.0,
        "turning_points": turning_point_ratio(rr),
        "shannon": shannon_entropy(rr),
        "sampen": sampen,
        # Lake & Moorman's coefficient of sample entropy: corrects SampEn for r and heart rate
        "cosen": sampen + np.log(2 * r) - np.log(mean) if np.isfinite(sampen) and r > 0 else float("nan"),
    }
