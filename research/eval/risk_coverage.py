"""Safety check: which words can be accepted automatically, and which need a human?

For each model, sort words by confidence (highest first). Accept the top words
up to a threshold; send the rest to a human reviewer. Report:
  coverage        share of words accepted automatically
  error rate      share of ACCEPTED words that are wrong (the safety number)
  sent to human   share of words flagged for review

Uses only existing result files (research/results/<model>__<split>.csv).
Models with no confidence column (Tesseract) are skipped.

    python -m research.eval.risk_coverage --split test
"""
import argparse
import csv
from pathlib import Path

from research.eval.normalize import normalize_label

RESULTS = Path("research/results")
THRESHOLDS = [0.99, 0.95, 0.9, 0.8, 0.7, 0.5, 0.0]


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = []
        for r in csv.DictReader(f):
            if r["confidence"] == "":
                continue
            rows.append((float(r["confidence"]),
                         normalize_label(r["pred"]) == normalize_label(r["ref"])))
    return rows


def report(name, rows):
    rows.sort(key=lambda x: -x[0])
    n = len(rows)
    print(f"\n{name}  (n={n})")
    print(f"{'threshold':>9} {'auto-accepted':>14} {'wrong among accepted':>22} {'sent to human':>14}")
    for t in THRESHOLDS:
        accepted = [ok for c, ok in rows if c >= t]
        k = len(accepted)
        wrong = k - sum(accepted)
        err = f"{100 * wrong / k:5.1f}%" if k else "   n/a"
        print(f"{t:9.2f} {100 * k / n:13.1f}% {err:>22} {100 * (n - k) / n:13.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    a = ap.parse_args(argv)
    files = sorted(RESULTS.glob(f"*__{a.split}.csv"))
    any_done = False
    for f in files:
        if f.name == "summary.csv":
            continue
        rows = load(f)
        if not rows:
            continue
        any_done = True
        report(f.stem.replace(f"__{a.split}", ""), rows)
    if not any_done:
        print("No models with confidence scores found for this split.")


if __name__ == "__main__":
    main()
