"""Post-hoc lexicon correction for RxHandBD recogniser outputs.

The lexicon is built from TRAIN labels only (optionally + val with --include-val),
so nothing from the evaluated split leaks into it.

Usage (from the repo root, venv active):
    python lexicon_correct.py --results research/results/trocr_ft__val.csv --threshold 85
    python lexicon_correct.py --results research/results/trocr_ft__val.csv --sweep

Pick the threshold on VAL only. Apply it to TEST once, at the end.
"""
import argparse
import csv
import re
import sys

from rapidfuzz import fuzz, process

try:  # use the repo's shared cleanup rule if available
    from research.eval.normalize import normalize
except Exception:
    def normalize(s):
        s = re.sub(r"\s+", " ", str(s).strip().lower())
        return s.strip(" .,;:!?\"'()[]{}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


def pick(cols, names, what, path):
    for n in names:
        if n in cols:
            return n
    sys.exit(f"\nCould not find the {what} column in {path}.\n"
             f"Columns found: {cols}\n"
             f"Paste this line to Claude so the script can be adjusted.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results CSV from run_baseline")
    ap.add_argument("--splits", default="research/splits/rxhandbd_splits.csv")
    ap.add_argument("--threshold", type=float, default=85)
    ap.add_argument("--sweep", action="store_true", help="try thresholds 70..95")
    ap.add_argument("--include-val", action="store_true",
                    help="add val labels to the lexicon (only for scoring TEST)")
    a = ap.parse_args()

    sp, spc = read_csv(a.splits)
    res, rc = read_csv(a.results)

    s_split = pick(spc, ["split"], "split", a.splits)
    s_label = pick(spc, ["label", "text", "truth", "gt"], "label", a.splits)
    use = {"train", "val"} if a.include_val else {"train"}
    lex = sorted({normalize(r[s_label]) for r in sp if r[s_split] in use})

    r_pred = pick(rc, ["pred", "prediction", "predicted", "text_pred", "hyp", "output"],
                  "prediction", a.results)
    r_true = pick(rc, ["label", "truth", "gt", "ref", "reference", "text_true", "true"],
                  "ground-truth", a.results)
    r_slice = next((c for c in ["slice", "seen", "seen_unseen", "group"] if c in rc), None)

    print(f"lexicon size {len(lex)} (from {sorted(use)}) | words scored {len(res)}")

    def fix(p, thr):
        p = normalize(p)
        m = process.extractOne(p, lex, scorer=fuzz.ratio)
        return m[0] if m and m[1] >= thr else p

    def report(thr):
        rows = {"all": [0, 0, 0]}
        for r in res:
            truth = normalize(r[r_true])
            pred = normalize(r[r_pred])
            fixed = fix(r[r_pred], thr)
            keys = ["all"]
            if r_slice:
                keys.append(str(r[r_slice]))
            for k in keys:
                rows.setdefault(k, [0, 0, 0])
                rows[k][0] += 1
                rows[k][1] += pred == truth
                rows[k][2] += fixed == truth
        for k, (n, b, af) in rows.items():
            print(f"thr {thr:>4.0f} | {k:<8} n={n:<5} exact before {b/n:6.1%} "
                  f"| after {af/n:6.1%} | change {(af-b)/n*100:+.1f} pts")

    for t in ([70, 75, 80, 85, 90, 95] if a.sweep else [a.threshold]):
        report(t)


if __name__ == "__main__":
    main()
