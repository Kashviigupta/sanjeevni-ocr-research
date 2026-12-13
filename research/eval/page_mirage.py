"""Whole-page test on MIRAGE-100: how many medicines on each page does the OCR find?

Two steps, so the slow OCR runs only once:

  1. OCR every page (PaddleOCR full pipeline: finds the lines, then reads them).
     Run in the paddle312 environment:
         python -m research.eval.page_mirage ocr
     Writes research/results/mirage_pages/paddleocr_pages.csv (raw OCR text).
     Do NOT commit that file: it is derived from CC BY-ND images.

  2. Score (either environment):
         python -m research.eval.page_mirage score

Scoring rule (agreed before looking at results):
  - Each page's label is a comma-separated list of medicines, e.g.
    "GLIMY TAB 4MG, TELMA 40MG TAB".
  - From each medicine we keep the BRAND: we drop dosage-form words
    (tab, cap, syp, inj, ...) and strength tokens (4mg, 40, 500mg, ...).
  - strict match: the brand appears as whole word(s) in the page's OCR text.
  - fuzzy match:  best rapidfuzz partial_ratio between the brand and any OCR
                  line is >= 85 (allows a letter or two wrong).
  - Reported: medicine recall (strict, fuzzy) and the share of pages where
    EVERY medicine was found, with 95% bootstrap intervals over pages.
  - No precision: MIRAGE gives no word positions and we have no Indian drug
    list yet, so extra text on the page cannot be judged.
"""
import argparse
import csv
import random
import re
from pathlib import Path

from research.eval.normalize import normalize_label

DATA = Path("research/datasets/mirage100")
OUT_DIR = Path("research/results/mirage_pages")
RAW = OUT_DIR / "paddleocr_pages.csv"
SCORES = Path("research/results/mirage_page_scores.csv")
FUZZY_MIN = 85
FORM_WORDS = {"tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules",
              "syp", "syrup", "inj", "injection", "susp", "suspension", "drop", "drops",
              "oint", "ointment", "cream", "gel", "sr", "er", "xr", "cr", "od", "mg",
              "ml", "mcg", "gm", "g", "iu", "%"}


def brand(med):
    toks = re.split(r"[\s\-]+", normalize_label(med))
    keep = [t for t in toks if t and t not in FORM_WORDS and not re.fullmatch(r"[\d.]+\w{0,3}", t)]
    return " ".join(keep)


def run_ocr():
    import os
    import numpy as np
    from PIL import Image
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en", use_textline_orientation=False,
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    enable_mkldnn=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA / "labels.csv", encoding="utf-8", newline="") as f:
        pages = list(csv.DictReader(f))
    with open(RAW, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "lines"])
        for i, p in enumerate(pages, 1):
            arr = np.array(Image.open(DATA / "images" / p["image_file"]).convert("RGB"))
            res = ocr.predict(arr)
            lines = res[0].get("rec_texts", []) if res else []
            w.writerow([p["image_file"], " | ".join(t.replace("|", " ") for t in lines)])
            print(f"{i}/{len(pages)} {p['image_file']}: {len(lines)} lines")
    print(f"saved {RAW}")


def boot(values, reps=1000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(reps))
    return sum(values) / n, means[int(0.025 * reps)], means[int(0.975 * reps)]


def score():
    from rapidfuzz import fuzz
    with open(DATA / "labels.csv", encoding="utf-8", newline="") as f:
        gold = {r["image_file"]: [m for m in r["medicines"].split(",") if m.strip()]
                for r in csv.DictReader(f)}
    with open(RAW, encoding="utf-8", newline="") as f:
        ocr = {r["image_file"]: r["lines"] for r in csv.DictReader(f)}

    rows, strict_p, fuzzy_p, all_s, all_f = [], [], [], [], []
    for img, meds in gold.items():
        lines = [re.sub(r"[\s\-]+", " ", normalize_label(l)) for l in ocr.get(img, "").split(" | ") if l.strip()]
        text = " " + " ".join(lines) + " "
        s_hits = f_hits = 0
        for m in meds:
            b = brand(m)
            if not b:
                continue
            s = f" {b} " in text
            best = max((fuzz.partial_ratio(b, l) for l in lines), default=0)
            f_ok = s or best >= FUZZY_MIN
            s_hits += s
            f_hits += f_ok
            rows.append([img, m.strip(), b, int(s), int(f_ok), round(best, 1)])
        n = len([m for m in meds if brand(m)])
        if n:
            strict_p.append(s_hits / n)
            fuzzy_p.append(f_hits / n)
            all_s.append(1.0 if s_hits == n else 0.0)
            all_f.append(1.0 if f_hits == n else 0.0)

    with open(SCORES, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "medicine", "brand", "strict", "fuzzy", "best_ratio"])
        w.writerows(rows)

    print(f"MIRAGE-100 page test, PaddleOCR, {len(strict_p)} pages, {len(rows)} medicines\n")
    for label, vals in (("medicine recall, strict", strict_p),
                        ("medicine recall, fuzzy (>=85)", fuzzy_p),
                        ("pages with ALL medicines, strict", all_s),
                        ("pages with ALL medicines, fuzzy", all_f)):
        m, lo, hi = boot(vals)
        print(f"{label:34} {100*m:5.1f}%  [{100*lo:.1f}%-{100*hi:.1f}%]")
    print(f"\nper-medicine detail: {SCORES}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ocr", "score"])
    {"ocr": run_ocr, "score": score}[ap.parse_args().step]()
