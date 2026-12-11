import csv, hashlib, pathlib, sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE / "PrescriptionBD" / "Dataset"
SPLITS = {
    "train": ("Training/training_labels.csv", "Training/training_words"),
    "val": ("Validation/validation_labels.csv", "Validation/validation_words"),
    "test": ("Testing/testing_labels.csv", "Testing/testing_words"),
}
OUT = HERE / "manifests" / "prescription_bd_manifest.csv"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

rows = []
for split, (csv_rel, img_dir) in SPLITS.items():
    with open(ROOT / csv_rel, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            img = ROOT / img_dir / r["IMAGE"]
            if not img.exists():
                sys.exit(f"missing {img}")
            rows.append({
                "split": split,
                "image": f"{split}/{r['IMAGE']}",
                "medicine": r["MEDICINE_NAME"].strip(),
                "generic": r["GENERIC_NAME"].strip(),
                "sha256": sha256(img),
            })

OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows written to", OUT)