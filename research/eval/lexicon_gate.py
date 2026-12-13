"""Safety check with a drug list: auto-accept a word only if the model is
confident AND the prediction exactly matches a known label. Everything else
goes to a human. This is a SEPARATE post-check experiment, not part of the
recogniser.

The list is built from TRAINING labels only (split == train in
research/splits/rxhandbd_splits.csv), so nothing from test leaks in.
Unseen test words can never be auto-accepted; that is expected and reported.

Words with no prediction or no confidence count as "sent to human".

    python -m research.eval.lexicon_gate --split test
"""
import argparse
import csv
from pathlib import Path

from research.eval.normalize import normalize_label

RESULTS = Path("research/results")
SPLITS = Path("research/splits/rxhandbd_splits.csv")
THRESHOLDS = [0.99, 0.95, 0.9, 0.8, 0.7, 0.5, 0.0]


def training_lexicon():
    with open(SPLITS, encoding="utf-8", newline="") as f:
        return {normalize_label(r["label"]) for r in csv.DictReader(f) if r["split"] == "train"}


def rows_of(path):
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            conf = float(r["confidence"]) if r["confidence"] not in ("", None) else None
            pred = normalize_label(r["pred"])
            out.append((conf, pred, pred == normalize_label(r["ref"]), r["slice"]))
    return out


def table(title, rows, lex, use_lex):
    n = len(rows)
    print(f"\n{title}  (n={n})")
    print(f"{'threshold':>9} {'auto-accepted':>14} {'wrong among accepted':>22} {'sent to human':>14}")
    for t in THRESHOLDS:
        acc = [ok for c, p, ok, _ in rows
               if c is not None and p and c >= t and (not use_lex or p in lex)]
        k = len(acc)
        err = f"{100 * (k - sum(acc)) / k:5.1f}%" if k else "   n/a"
        print(f"{t:9.2f} {100 * k / n:13.1f}% {err:>22} {100 * (n - k) / n:13.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    a = ap.parse_args(argv)
    lex = training_lexicon()
    print(f"Drug list: {len(lex)} unique training labels")
    for f in sorted(RESULTS.glob(f"*__{a.split}.csv")):
        rows = rows_of(f)
        if not any(c is not None for c, *_ in rows):
            continue
        name = f.stem.replace(f"__{a.split}", "")
        table(f"{name}: confidence only", rows, lex, False)
        table(f"{name}: confidence + drug list", rows, lex, True)
        for sl in ("seen", "unseen"):
            table(f"{name}: confidence + drug list, {sl} words", [r for r in rows if r[3] == sl], lex, True)


if __name__ == "__main__":
    main()
