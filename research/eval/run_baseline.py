"""Run one recogniser over a split and save its predictions.

    python -m research.eval.run_baseline research.baselines.example_tesseract --split val
    python -m research.eval.run_baseline research.baselines.example_tesseract --split test --final

The TEST split is locked: it only runs with --final, once per finished model.
Tune on --split val (the default).

A recogniser module needs:
    NAME = "short_unique_name"
    def load():            # load weights once, return the recogniser
        def recognise(pil_image):
            return "predicted text"          # or ("predicted text", confidence_0_to_1)
        return recognise
"""
import argparse
import csv
import importlib
import time
from pathlib import Path

from PIL import Image

from research.eval import score_results

DEFAULT_DATA = Path("research/datasets/RxHandBD")
DEFAULT_SPLITS = Path("research/splits/rxhandbd_splits.csv")
DEFAULT_OUT = Path("research/results")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("module", help="dotted path, e.g. research.baselines.example_tesseract")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required to run the locked test split")
    ap.add_argument("--limit", type=int, help="only the first N images (quick check)")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    if a.split == "test" and not a.final:
        raise SystemExit("The test split is locked. Tune on --split val; "
                         "add --final only for a finished model.")

    mod = importlib.import_module(a.module)
    recognise = mod.load()

    with open(a.splits, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{mod.NAME}: reading {len(rows)} {a.split} images ...")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{mod.NAME}__{a.split}.csv"
    fields = ["image_id", "model", "split", "slice", "ref", "pred", "confidence", "seconds"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            img = Image.open(Path(a.data_dir) / r["image_subdir"] / r["image_id"]).convert("RGB")
            t0 = time.perf_counter()
            res = recognise(img)
            dt = time.perf_counter() - t0
            pred, conf = (res[0], res[1]) if isinstance(res, (tuple, list)) else (res, "")
            w.writerow({"image_id": r["image_id"], "model": mod.NAME, "split": a.split,
                        "slice": r["slice"], "ref": r["label"], "pred": pred or "",
                        "confidence": conf, "seconds": round(dt, 4)})
    print(f"saved {out_path}\n")
    score_results.report(out_dir, files=[out_path], write_summary=False)
    return out_path


if __name__ == "__main__":
    main()
