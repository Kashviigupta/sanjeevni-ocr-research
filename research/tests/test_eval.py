import csv
import sys
from pathlib import Path

import pytest
from PIL import Image

from research.eval import make_splits, metrics, run_baseline, score_results
from research.eval.normalize import normalize_label


def make_fake(root: Path):
    """Same layout as RxHandBD: Train_Set/, Test_Set/, Train_Label.csv, Test_Labels.csv."""
    (root / "Train_Set").mkdir(parents=True)
    (root / "Test_Set").mkdir()
    vocab = ["Napa", "Seclo", "5% dns", "m-lucas 10", "Dexter", "Nexe"]
    train = [(f"P{21 + i:04d}.jpg", vocab[i % len(vocab)]) for i in range(100)]
    test_labels = ["Napa.", "SECLO ", "Dexter", "Brandnew", "Another  New", "Nexe", "zzz", "Napa"]
    test = [(f"P{1 + i:04d}.jpg", t) for i, t in enumerate(test_labels)]
    for name, rows, d in (("Train_Label.csv", train, "Train_Set"), ("Test_Labels.csv", test, "Test_Set")):
        with open(root / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Images", "Text"])
            w.writerows(rows)
        for img, _ in rows:
            Image.new("RGB", (128, 128), "white").save(root / d / img)
    return train, test


def test_normalize():
    assert normalize_label("Napa.") == "napa"
    assert normalize_label("  Clavusef   SW ") == "clavusef sw"
    assert normalize_label("m-lucas 10") == "m-lucas 10"
    assert normalize_label("5% dns") == "5% dns"
    assert normalize_label(None) == ""


def test_metrics():
    s = metrics.summarise([("napa", "napa"), ("napa", "nap")], reps=50)
    assert s["n"] == 2 and s["exact"] == 0.5
    assert s["cer"] == pytest.approx(1 / 8)  # 1 edit over 8 reference characters
    assert metrics.summarise([]) is None


def test_splits(tmp_path):
    data = tmp_path / "RxHandBD"
    train, test = make_fake(data)
    out = tmp_path / "splits.csv"
    rows = make_splits.build_splits(data, out, 0.10)
    by = lambda s: [r for r in rows if r["split"] == s]

    assert len(by("val")) == 10 and len(by("train")) == 90 and len(by("test")) == 8
    # validation is the LAST contiguous block of training ids
    assert [r["image_id"] for r in by("val")] == [t[0] for t in train[-10:]]
    # disjoint
    ids = [r["image_id"] for r in rows]
    assert len(ids) == len(set(ids))

    tr_vocab = {r["label_norm"] for r in by("train")}
    tv_vocab = tr_vocab | {r["label_norm"] for r in by("val")}
    for r in by("test"):
        assert r["slice"] == ("seen" if r["label_norm"] in tv_vocab else "unseen")
    for r in by("val"):
        assert r["slice"] == ("seen" if r["label_norm"] in tr_vocab else "unseen")
    assert {r["label_norm"] for r in by("test") if r["slice"] == "unseen"} == {"brandnew", "another new", "zzz"}
    assert all(r["slice"] == "" for r in by("train"))
    # the written file round-trips
    with open(out, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == len(rows)


def test_run_and_score(tmp_path, monkeypatch, capsys):
    data = tmp_path / "RxHandBD"
    make_fake(data)
    splits = tmp_path / "splits.csv"
    make_splits.build_splits(data, splits, 0.10)

    (tmp_path / "stub_model.py").write_text(
        "NAME = 'stub_napa'\n"
        "def load():\n"
        "    return lambda img: ('Napa', 0.9)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    args = ["stub_model", "--data-dir", str(data), "--splits", str(splits), "--out-dir", str(tmp_path / "res")]

    # test split is locked without --final
    with pytest.raises(SystemExit):
        run_baseline.main(args + ["--split", "test"])

    out = run_baseline.main(args + ["--split", "test", "--final"])
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert set(rows[0]) == {"image_id", "model", "split", "slice", "ref", "pred", "confidence", "seconds"}
    assert rows[0]["confidence"] == "0.9"

    text = score_results.report(tmp_path / "res")
    expected_exact = sum(normalize_label(r["ref"]) == "napa" for r in rows) / len(rows)
    assert f"{expected_exact:.1%}" in text and "unseen" in text
    assert (tmp_path / "res" / "summary.csv").exists()
