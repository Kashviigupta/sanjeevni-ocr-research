"""Read-only sanity checks on RxHandBD. Run from the folder holding both dataset folders.

Answers: do files and labels line up? Are Original and BD the same images?
How much do test labels overlap with training labels (leakage check)?
"""
import csv
import collections
import hashlib
import random
import re
from pathlib import Path
from PIL import Image

BD = Path("RxHandBD")
ORIG = Path("RxHand Original")
TRAIN_DIR, TEST_DIR = BD / "Train_Set", BD / "Test_Set"
ORIG_DIR = ORIG / "RxHand-Handwritten Prescription Word Image Dataset"


def read_labels(path):
    """First two columns only (the Original CSV has many empty extra columns)."""
    out = {}
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for r in rows:
            if len(r) >= 2 and r[0].strip():
                out[r[0].strip()] = r[1].strip()
    return out


def key(s):
    return re.sub(r"\s+", " ", s.lower().strip())


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


train = read_labels(BD / "Train_Label.csv")
test = read_labels(BD / "Test_Labels.csv")
orig = read_labels(ORIG / "Prescription_Labels.csv")

print("1. COUNTS")
print(f"   train labels {len(train)} | test labels {len(test)} | original labels {len(orig)}")
for name, labels, d in (("train", train, TRAIN_DIR), ("test", test, TEST_DIR), ("original", orig, ORIG_DIR)):
    files = {p.name for p in d.glob("*.jpg")}
    print(f"   {name}: {len(files)} images; labels without image {len(set(labels) - files)}; "
          f"images without label {len(files - set(labels))}; empty labels {sum(1 for v in labels.values() if not v)}")

print("\n2. DO 'Original' AND 'BD' MATCH?")
both = {**train, **test}
same_ids = set(both) & set(orig)
diff = [i for i in same_ids if key(both[i]) != key(orig[i])]
print(f"   ids in both: {len(same_ids)} | label differs: {len(diff)}", diff[:5])
sample = random.Random(0).sample(sorted(same_ids), min(50, len(same_ids)))
n_same = 0
for i in sample:
    bd_path = (TRAIN_DIR if i in train else TEST_DIR) / i
    if (ORIG_DIR / i).exists() and bd_path.exists() and md5(ORIG_DIR / i) == md5(bd_path):
        n_same += 1
print(f"   byte-identical images in a random sample of {len(sample)}: {n_same}")

print("\n3. IMAGE SIZES (random 300 across all images)")
paths = list(TRAIN_DIR.glob("*.jpg")) + list(TEST_DIR.glob("*.jpg")) + list(ORIG_DIR.glob("*.jpg"))
sizes = collections.Counter(Image.open(p).size for p in random.Random(1).sample(paths, min(300, len(paths))))
print("  ", dict(sizes))

print("\n4. LEAKAGE: do test labels also appear in training?")
tr = collections.Counter(key(v) for v in train.values())
te = collections.Counter(key(v) for v in test.values())
seen_samples = sum(c for k, c in te.items() if k in tr)
seen_unique = sum(1 for k in te if k in tr)
print(f"   unique labels: train {len(tr)}, test {len(te)}")
print(f"   test SAMPLES whose label is in train: {seen_samples}/{sum(te.values())} = {seen_samples / sum(te.values()):.1%}")
print(f"   test UNIQUE labels seen in train:     {seen_unique}/{len(te)} = {seen_unique / len(te):.1%}")
print("   some test-only labels:", [k for k in te if k not in tr][:10])

print("\n5. WHAT THE LABELS LOOK LIKE")
allv = [key(v) for v in {**train, **test}.values()]
n_digit = sum(1 for v in allv if re.search(r"[0-9]", v))
print(f"   labels containing a digit: {n_digit}/{len(allv)}")
print(f"   labels with 2+ words:      {sum(len(v.split()) > 1 for v in allv)}/{len(allv)}")
print("   most common in train:", tr.most_common(12))
print("   labels seen only once in train:", sum(1 for c in tr.values() if c == 1), "of", len(tr))
