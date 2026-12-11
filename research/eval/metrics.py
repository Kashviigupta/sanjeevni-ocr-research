"""Exact-match and character error rate, with bootstrap 95% intervals.

CER here is corpus level: total edit distance / total reference characters.
Bootstrap resamples individual words. RxHandBD has no writer or prescription
IDs, so the intervals are probably a little too narrow; say so in the paper.
"""
import numpy as np
from rapidfuzz.distance import Levenshtein


def per_sample(ref_norm: str, pred_norm: str):
    edits = Levenshtein.distance(ref_norm, pred_norm)
    return edits, max(len(ref_norm), 1), int(ref_norm == pred_norm)


def _agg(stats):
    return stats[:, 2].mean(), stats[:, 0].sum() / stats[:, 1].sum()


def summarise(pairs, reps: int = 1000, seed: int = 0):
    """pairs: iterable of (ref_norm, pred_norm). Returns a dict or None if empty."""
    stats = np.array([per_sample(r, p) for r, p in pairs], dtype=float)
    n = len(stats)
    if n == 0:
        return None
    exact, cer = _agg(stats)
    rng = np.random.default_rng(seed)
    ems, cers = [], []
    for _ in range(reps):
        e, c = _agg(stats[rng.integers(0, n, n)])
        ems.append(e)
        cers.append(c)
    e_lo, e_hi = np.percentile(ems, [2.5, 97.5])
    c_lo, c_hi = np.percentile(cers, [2.5, 97.5])
    return {"n": n, "exact": exact, "exact_lo": e_lo, "exact_hi": e_hi,
            "cer": cer, "cer_lo": c_lo, "cer_hi": c_hi}
