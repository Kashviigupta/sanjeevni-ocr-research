"""Score every results CSV in research/results and print one comparison table.

    python -m research.eval.score_results

A results CSV has: image_id, model, split, slice, ref, pred, confidence, seconds.
Normalisation is applied here, so changing normalize_label rescores everything.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from research.eval.metrics import summarise
from research.eval.normalize import normalize_label

DEFAULT_DIR = Path("research/results")


def report(results_dir=DEFAULT_DIR, files=None, write_summary=True):
    results_dir = Path(results_dir)
    files = files or sorted(p for p in results_dir.glob("*__*.csv"))
    groups = defaultdict(list)
    for p in files:
        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                groups[(r["model"], r["split"])].append(r)

    lines, out_rows = [], []
    head = f"{'model':<28}{'split':<6}{'slice':<8}{'n':>6}  {'exact match':>20}  {'CER':>20}"
    lines += [head, "-" * len(head)]
    for (model, split), rows in sorted(groups.items()):
        for sl in ("all", "seen", "unseen"):
            sub = rows if sl == "all" else [r for r in rows if r["slice"] == sl]
            s = summarise([(normalize_label(r["ref"]), normalize_label(r["pred"])) for r in sub])
            if s is None:
                continue
            lines.append(f"{model:<28}{split:<6}{sl:<8}{s['n']:>6}  "
                         f"{s['exact']:>7.1%} [{s['exact_lo']:.1%}-{s['exact_hi']:.1%}]  "
                         f"{s['cer']:>7.3f} [{s['cer_lo']:.3f}-{s['cer_hi']:.3f}]")
            out_rows.append({"model": model, "split": split, "slice": sl, **{k: round(v, 4) for k, v in s.items()}})
    text = "\n".join(lines)
    print(text)
    if write_summary and out_rows:
        with open(results_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(DEFAULT_DIR))
    a = ap.parse_args(argv)
    report(a.results_dir)


if __name__ == "__main__":
    main()
