import csv

import pytest

from research.eval import aggregate_seeds as A


def _write(path, model, preds):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "model", "split", "slice", "ref", "pred", "confidence", "seconds"])
        for i, (ref, pred, sl) in enumerate(preds):
            w.writerow([f"P{i}.jpg", model, "val", sl, ref, pred, "", 0])


def test_group_name():
    assert A.group_name("crnn_aug") == "crnn_aug"
    assert A.group_name("crnn_aug_s2") == "crnn_aug"
    assert A.group_name("paddleocr_rec") == "paddleocr_rec"


def test_aggregate(tmp_path):
    data = [("napa", "napa", "seen"), ("seclo", "seclo", "seen"),
            ("dexter", "dexter", "unseen"), ("nexe", "nexe", "unseen")]
    # seed 0: 2/4 exact ; seed 1: 4/4 exact ; plus an unrelated single-run model
    _write(tmp_path / "m__val.csv", "m", [(r, p if i < 2 else "x", s) for i, (r, p, s) in enumerate(data)])
    _write(tmp_path / "m_s1__val.csv", "m_s1", data)
    _write(tmp_path / "other__val.csv", "other", data)

    rows = {(r["group"], r["slice"]): r for r in A.aggregate(tmp_path, prefix="m", split="val")}
    assert ("other", "all") not in rows                     # prefix filter works
    r = rows[("m", "all")]
    assert r["runs"] == 2 and r["n_words"] == 4
    assert r["exact_mean"] == pytest.approx(0.75)
    assert (r["exact_min"], r["exact_max"]) == (0.5, 1.0)
    assert rows[("m", "unseen")]["exact_min"] == 0.0        # seed 0 got both unseen words wrong
    assert rows[("m", "seen")]["exact_mean"] == 1.0
