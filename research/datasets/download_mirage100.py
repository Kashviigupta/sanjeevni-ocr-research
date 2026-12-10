"""Save the MIRAGE 100-record sample as images + labels + a hash manifest.

Source: huggingface.co/datasets/chaithanyakota/100-handwritten-medical-records
Paper:  Mankash et al., "MIRAGE", arXiv:2410.09729
License: CC BY-ND 4.0. Cite the paper, give credit, and do not redistribute
modified copies. Keep the images out of any public repository.

EASIEST WAY (no network code, works around SSL problems):
  1. In your browser open the dataset page -> "Files and versions" tab.
  2. Open the data/ folder and download the .parquet file(s) (the train one).
  3. Put the file next to this script, then run:
         python download_mirage100.py train-00000-of-00001.parquet
     (use your real file name)

Setup once:   pip install pyarrow pillow

AUTOMATIC WAY (needs a working network setup for Hugging Face):
         pip install datasets pillow
         python download_mirage100.py

Output (in ./mirage100/):
  images/mirage_000.png ...    labels.csv (id, image_file, medicines)
  manifest.csv (id, image_file, sha256)
"""
import csv
import hashlib
import io
import sys
from pathlib import Path

from PIL import Image

REPO = "chaithanyakota/100-handwritten-medical-records"
OUT = Path("mirage100")
IMG_DIR = OUT / "images"


def rows_from_parquet(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    print(f"Read {table.num_rows} rows. Columns: {table.column_names}")
    for r in table.to_pylist():
        img = r["image"]
        data = img["bytes"] if isinstance(img, dict) else img
        yield Image.open(io.BytesIO(data)), r["medicines"]


def rows_from_hub():
    from datasets import load_dataset

    ds = load_dataset(REPO, split="train")
    print(f"Loaded {len(ds)} rows. Columns: {ds.column_names}")
    for r in ds:
        yield r["image"], r["medicines"]


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    source = rows_from_parquet(sys.argv[1]) if len(sys.argv) > 1 else rows_from_hub()

    labels, manifest = [], []
    for i, (image, medicines) in enumerate(source):
        name = f"mirage_{i:03d}.png"
        path = IMG_DIR / name
        image.convert("RGB").save(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        labels.append([i, name, medicines])
        manifest.append([i, name, sha])

    for fname, header, rows in (
        ("labels.csv", ["id", "image_file", "medicines"], labels),
        ("manifest.csv", ["id", "image_file", "sha256"], manifest),
    ):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    print(f"\nSaved {len(labels)} images and labels to {OUT.resolve()}")
    print("\nFirst 5 labels (raw, copy these back to Claude):\n")
    for row in labels[:5]:
        print(f"[{row[0]}] {row[2]!r}\n")


if __name__ == "__main__":
    main()
