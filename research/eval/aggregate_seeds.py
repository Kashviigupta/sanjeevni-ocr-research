"""Average repeated training runs (seeds) of the same model configuration.

    python -m research.eval.aggregate_seeds --prefix crnn
    python -m research.eval.aggregate_seeds --prefix crnn --split test

Runs are grouped by name: 'crnn_aug', 'crnn_aug_s1', 'crnn_aug_s2' form one group,
'crnn_aug'. For each group, split and slice it prints the mean and the min-max range
of exact match and CER ACROSS RUNS. The range shows training variability only
(same data, different random seed), not uncertainty from a small test set; the
per-run bootstrap intervals in score_results cover that.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from research.eval.metrics import per_sample
from research.eval.normalize import normalize_label

DEFAULT_DIR = Path("research/results")


def group_name(model: str) -> str:
    return re.sub(r"_s\d+$", "", model)


def run_metrics(rows):
    """Point estimates for one run: (exact_match, corpus CER)."""
    st = [per_sample(normalize_label(r["ref"]), normalize_label(r["pred"])) for r in rows]
    edits = sum(s[0] for s in st)
    chars = sum(s[1] for s in st)
    return sum(s[2] for s in st) / len(st), edits / chars


def aggregate(results_dir=DEFAULT_DIR, prefix="", split="val"):
    runs = defaultdict(lambda: defaultdict(list))   # (group, slice) -> model -> rows
    for p in sorted(Path(results_dir).glob(f"*__{split}.csv")):
        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if not r["model"].startswith(prefix):
                    continue
                g = group_name(r["model"])
                runs[(g, "all")][r["model"]].append(r)
                runs[(g, r["slice"])][r["model"]].append(r)

    out = []
    for (g, sl), by_model in sorted(runs.items()):
        ems, cers = zip(*(run_metrics(rows) for rows in by_model.values()))
        out.append({"group": g, "split": split, "slice": sl, "runs": len(by_model),
                    "n_words": len(next(iter(by_model.values()))),
                    "exact_mean": sum(ems) / len(ems), "exact_min": min(ems), "exact_max": max(ems),
                    "cer_mean": sum(cers) / len(cers), "cer_min": min(cers), "cer_max": max(cers)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--prefix", default="", help="only models whose name starts with this, e.g. crnn")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args(argv)

    rows = aggregate(a.results_dir, a.prefix, a.split)
    if not rows:
        raise SystemExit(f"No results files for split '{a.split}' with prefix '{a.prefix}'.")
    head = f"{'group':<14}{'split':<6}{'slice':<8}{'runs':>5}{'words':>7}  {'exact match: mean [min-max]':>30}  {'CER: mean [min-max]':>26}"
    print(head + "\n" + "-" * len(head))
    for r in rows:
        print(f"{r['group']:<14}{r['split']:<6}{r['slice']:<8}{r['runs']:>5}{r['n_words']:>7}  "
              f"{r['exact_mean']:>10.1%} [{r['exact_min']:.1%}-{r['exact_max']:.1%}]"
              f"  {r['cer_mean']:>8.3f} [{r['cer_min']:.3f}-{r['cer_max']:.3f}]")
    out = Path(a.results_dir) / f"seed_summary_{a.split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
