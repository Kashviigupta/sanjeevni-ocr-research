import csv
import os

import pytest
from PIL import Image, ImageDraw, ImageFont

torch = pytest.importorskip("torch")

from research.crnn import model as M
from research.crnn import train as T
from research.eval import make_splits, run_baseline


def test_charset_and_decode():
    cs = M.Charset.from_labels(["napa", "seclo"])
    assert cs.decode_ids(cs.encode("napa")) == "napa"
    # CTC collapse: repeats merge, blank separates real double letters
    a, p = cs.index["a"], cs.index["p"]
    assert cs.decode_ids([a, a, 0, a, p, p]) == "aap"
    assert cs.encode("zz") == []  # unknown characters are skipped


def test_model_shapes_and_augment():
    x = torch.rand(4, 1, 128, 128)
    xa = M.augment(x)
    assert xa.shape == x.shape and xa.min() >= 0 and xa.max() <= 1
    net = M.CRNN(20)
    assert net(M.standardise(xa)).shape == (4, 64, 20)


def _render_dataset(root, words):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    (root / "Train_Set").mkdir(parents=True); (root / "Test_Set").mkdir()
    rows_train, rows_test = [], []
    for i in range(120):
        w = words[i % len(words)]
        img = Image.new("L", (128, 128), 190)
        ImageDraw.Draw(img).text((8, 40), w, font=font, fill=30)
        name = f"P{21 + i:04d}.jpg"; img.save(root / "Train_Set" / name); rows_train.append((name, w))
    for i in range(6):
        w = words[i % len(words)]
        img = Image.new("L", (128, 128), 190)
        ImageDraw.Draw(img).text((8, 40), w, font=font, fill=30)
        name = f"P{1 + i:04d}.jpg"; img.save(root / "Test_Set" / name); rows_test.append((name, w))
    for fname, rows in (("Train_Label.csv", rows_train), ("Test_Labels.csv", rows_test)):
        with open(root / fname, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Images", "Text"]); w.writerows(rows)


@pytest.mark.skipif(not os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), reason="needs a font")
def test_train_smoke_and_plugin(tmp_path, monkeypatch):
    data = tmp_path / "RxHandBD"
    _render_dataset(data, ["napa", "seclo", "dexter", "nexe"])
    splits = tmp_path / "splits.csv"
    make_splits.build_splits(data, splits, 0.10)

    ckpt = T.main(["--name", "smoke", "--epochs", "3", "--batch", "8", "--limit-train", "24", "--augment", "--device", "cpu",
                   "--data-dir", str(data), "--splits", str(splits), "--out-dir", str(tmp_path / "ck")])
    assert ckpt.exists()
    log = list(csv.DictReader(open(tmp_path / "ck" / "smoke_log.csv")))
    assert float(log[-1]["train_loss"]) < float(log[0]["train_loss"])  # it learns something

    monkeypatch.setenv("CRNN_CHECKPOINT", str(ckpt))
    out = run_baseline.main(["research.baselines.crnn_ctc", "--split", "val", "--data-dir", str(data),
                             "--splits", str(splits), "--out-dir", str(tmp_path / "res")])
    assert out.name == "smoke__val.csv"
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 12 and rows[0]["confidence"] != ""
