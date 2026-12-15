import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "RxHandBD"
OUTPUT = ROOT / "paddleocr_rec"
SPLITS = ROOT.parent / "splits" / "rxhandbd_splits.csv"

EXPECTED = {
    "train": 4017,
    "val": 446,
    "test": 1114,
}

with open(SPLITS, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

OUTPUT.mkdir(parents=True, exist_ok=True)

# Remove only previously generated PaddleOCR dataset copies.
for split in EXPECTED:
    folder = OUTPUT / split
    if folder.exists():
        shutil.rmtree(folder)
    (OUTPUT / f"{split}.txt").unlink(missing_ok=True)

counts = {split: 0 for split in EXPECTED}

for row in rows:
    split = row["split"].strip().lower()
    filename = row["image_id"].strip()
    label = row["label_norm"].strip()

    if split not in EXPECTED:
        raise ValueError(f"Unknown split: {split}")

    if not label:
        continue

    if any(c in label for c in "\t\r\n"):
        raise ValueError(f"Invalid label: {filename}")

    source = SOURCE / row["image_subdir"] / filename

    if not source.is_file():
        raise FileNotFoundError(f"Missing image: {source}")

    image_folder = OUTPUT / split
    image_folder.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source, image_folder / filename)

    with open(OUTPUT / f"{split}.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{split}/{filename}\t{label}\n")

    counts[split] += 1

print("\nPrepared dataset:")
for split, count in counts.items():
    print(f"{split}: {count}")

if counts != EXPECTED:
    raise RuntimeError(
        f"Unexpected split counts. Expected {EXPECTED}, got {counts}"
    )

print("\nSUCCESS: Shared split reproduced exactly.")
print(f"Output: {OUTPUT}")
