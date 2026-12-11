"""Create the shared RxHandBD split file. Deterministic: no random numbers.

    python -m research.eval.make_splits

Rules
  test   = the official RxHandBD test set, untouched (1,115 words).
  val    = the LAST 10% of the official training set by file order (P-number),
           a contiguous block, because neighbouring images may share a prescription.
  train  = the rest of the official training set.

Slices (the 'slice' column)
  test rows: 'seen'   label also occurs in train OR val
             'unseen' label occurs in neither   <- tests reading, not memorising
             (defined against the full official training set, so it stays valid
              if you later fold val back into training)
  val rows : 'seen' / 'unseen' relative to the train part only
  train rows: blank
Labels are compared after normalize_label().
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path

from research.eval.normalize import normalize_label

DEFAULT_DATA = Path("research/datasets/RxHandBD")
DEFAULT_OUT = Path("research/splits/rxhandbd_splits.csv")


def _find_csv(data_dir: Path, prefix: str) -> Path:
    hits = sorted(p for p in data_dir.glob("*.csv") if p.name.lower().startswith(prefix))
    if not hits:
        raise FileNotFoundError(f"No CSV starting with '{prefix}' in {data_dir}")
    return hits[0]


def _read_labels(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = csv.reader(f)
        next(rows)  # header: Images,Text
        for r in rows:
            if len(r) >= 2 and r[0].strip():
                out[r[0].strip()] = r[1].strip()
    return out


def _num(image_id: str) -> int:
    return int(re.search(r"\d+", image_id).group())


def build_splits(data_dir=DEFAULT_DATA, out_path=DEFAULT_OUT, val_frac: float = 0.10):
    data_dir, out_path = Path(data_dir), Path(out_path)
    train_all = _read_labels(_find_csv(data_dir, "train"))
    test = _read_labels(_find_csv(data_dir, "test"))

    ids = sorted(train_all, key=_num)
    n_val = round(len(ids) * val_frac)
    val_ids, train_ids = ids[len(ids) - n_val:], ids[:len(ids) - n_val]

    train_norm = {normalize_label(train_all[i]) for i in train_ids}
    trainval_norm = train_norm | {normalize_label(train_all[i]) for i in val_ids}

    rows = []
    for i in train_ids:
        rows.append(dict(image_id=i, split="train", image_subdir="Train_Set",
                         label=train_all[i], label_norm=normalize_label(train_all[i]), slice=""))
    for i in val_ids:
        n = normalize_label(train_all[i])
        rows.append(dict(image_id=i, split="val", image_subdir="Train_Set", label=train_all[i],
                         label_norm=n, slice="seen" if n in train_norm else "unseen"))
    for i in sorted(test, key=_num):
        n = normalize_label(test[i])
        rows.append(dict(image_id=i, split="test", image_subdir="Test_Set", label=test[i],
                         label_norm=n, slice="seen" if n in trainval_norm else "unseen"))

    assert len({r["image_id"] for r in rows}) == len(rows), "an image id appears in two splits"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "split", "image_subdir", "label", "label_norm", "slice"])
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--val-frac", type=float, default=0.10)
    a = ap.parse_args(argv)

    rows = build_splits(a.data_dir, a.out, a.val_frac)
    count = lambda s, sl=None: sum(r["split"] == s and (sl is None or r["slice"] == sl) for r in rows)
    print(f"train {count('train')} | val {count('val')} | test {count('test')}")
    print(f"test slices: seen {count('test', 'seen')} | unseen {count('test', 'unseen')}"
          "   (against train+val)")
    print(f"val  slices: seen {count('val', 'seen')} | unseen {count('val', 'unseen')}"
          "   (against train only)")
    missing = [r["image_id"] for r in rows
               if not (Path(a.data_dir) / r["image_subdir"] / r["image_id"]).exists()]
    print(f"images missing on disk: {len(missing)}", missing[:5])
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    print(f"wrote {a.out}\nsha256 {sha}")


if __name__ == "__main__":
    main()
