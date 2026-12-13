import csv
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from PIL import Image

from research.eval import make_splits
from research.trocr import common, train as T

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 -%."


class FakeTokenizer:
    """Mimics the RoBERTa convention TrOCR uses: <s>=0, <pad>=1, </s>=2."""
    pad_token_id, cls_token_id = 1, 0

    def __call__(self, texts, padding=None, max_length=None, truncation=None):
        single = isinstance(texts, str)
        rows = []
        for t in ([texts] if single else texts):
            ids = [0] + [3 + CHARS.index(c) for c in t if c in CHARS] + [2]
            if max_length:
                ids = ids[:max_length]
            if padding == "max_length":
                ids += [1] * (max_length - len(ids))
            rows.append(ids)
        return SimpleNamespace(input_ids=rows[0] if single else rows)

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(CHARS[i - 3] for i in row if i >= 3 and i - 3 < len(CHARS)) for row in ids.tolist()]


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.image_processor = SimpleNamespace(size={"height": 32, "width": 32},
                                               image_mean=[0.5] * 3, image_std=[0.5] * 3)

    def save_pretrained(self, path):
        (path / "fake_processor.json").write_text("{}")

    @classmethod
    def from_pretrained(cls, path):
        assert (path / "fake_processor.json").exists()
        return cls()


def tiny_model():
    from transformers import (TrOCRConfig, ViTConfig, VisionEncoderDecoderConfig, VisionEncoderDecoderModel)
    enc = ViTConfig(image_size=32, patch_size=16, num_channels=3, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=64)
    dec = TrOCRConfig(vocab_size=64, d_model=32, decoder_layers=2, decoder_attention_heads=2, decoder_ffn_dim=64,
                      max_position_embeddings=64, cross_attention_hidden_size=32)
    cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    return VisionEncoderDecoderModel(config=cfg)


def fake_loader(_model_id):
    torch.manual_seed(0)
    return tiny_model(), FakeProcessor()


def test_prepare_pixels_and_labels():
    x = torch.rand(2, 1, 128, 128)
    px = common.prepare_pixels(x, (32, 32), [0.5] * 3, [0.5] * 3)
    assert px.shape == (2, 3, 32, 32) and px.min() >= -1.001 and px.max() <= 1.001
    lab = common.encode_labels(FakeTokenizer(), ["napa", "ab"], 8)
    assert lab.shape == (2, 8) and lab[0, 0] == 0 and lab[1, -1] == -100 and (lab == 1).sum() == 0


def _dataset(root):
    (root / "Train_Set").mkdir(parents=True); (root / "Test_Set").mkdir()
    words = ["napa", "seclo", "dexter", "nexe"]
    tr = [(f"P{21 + i:04d}.jpg", words[i % 4]) for i in range(40)]
    te = [(f"P{1 + i:04d}.jpg", words[i % 4]) for i in range(4)]
    for name, rows, d in (("Train_Label.csv", tr, "Train_Set"), ("Test_Labels.csv", te, "Test_Set")):
        with open(root / name, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Images", "Text"]); w.writerows(rows)
        for img, _ in rows:
            Image.new("L", (128, 128), 180).save(root / d / img)


def test_train_smoke_and_reload(tmp_path):
    data = tmp_path / "RxHandBD"; _dataset(data)
    splits = tmp_path / "s.csv"; make_splits.build_splits(data, splits, 0.10)
    base = ["--data-dir", str(data), "--splits", str(splits), "--out-dir", str(tmp_path / "ck"),
            "--device", "cpu", "--batch", "4", "--accum", "2", "--limit-train", "16"]

    # the memory-probe mode stops early and writes nothing to evaluate
    assert T.main(["--name", "probe", "--max-steps", "2"] + base, loader=fake_loader) is None

    best = T.main(["--name", "smoke", "--epochs", "2", "--augment"] + base, loader=fake_loader)
    assert (best / "meta.json").exists() and (best / "fake_processor.json").exists()
    log = list(csv.DictReader(open(tmp_path / "ck" / "smoke_log.csv")))
    assert len(log) >= 1 and float(log[0]["train_loss"]) > 0
    assert "val" in json.loads((best / "meta.json").read_text())

    # the saved folder reloads and predicts through the plug-in helpers
    model, proc = common.load_finetuned(best, "cpu", processor_cls=FakeProcessor)
    size, mean, std = common.image_settings(proc)
    out = common.predict(model, proc.tokenizer, torch.rand(3, 1, 128, 128), size, mean, std, bs=2, max_new_tokens=6)
    assert len(out) == 3 and all(isinstance(s, str) for s in out)


def test_ensure_special_ids_copies_from_decoder():
    """Hub-style config: ids live on the decoder only, and forward(labels=...) needs them on top."""
    model = tiny_model()
    assert getattr(model.config, "pad_token_id", None) is None
    found = common.ensure_special_ids(model, FakeTokenizer())
    assert model.config.pad_token_id == 1 and model.config.decoder_start_token_id == 2
    assert found["pad_token_id"][1] == "decoder config"
    labels = common.encode_labels(FakeTokenizer(), ["napa", "ab"], 8)
    out = model(pixel_values=torch.rand(2, 3, 32, 32), labels=labels)
    assert out.loss.item() > 0


def test_image_settings_reads_real_processor_objects():
    """Newer transformers returns a SizeDict, not a dict; older ones return a dict or an int."""
    ip = transformers.ViTImageProcessor(size={"height": 384, "width": 384},
                                        image_mean=[0.5] * 3, image_std=[0.5] * 3)
    assert common.image_settings(SimpleNamespace(image_processor=ip)) == ((384, 384), [0.5] * 3, [0.5] * 3)
    plain = SimpleNamespace(size={"height": 64, "width": 48}, image_mean=(0.1, 0.2, 0.3), image_std=(1, 1, 1))
    assert common.image_settings(SimpleNamespace(image_processor=plain)) == ((64, 48), [0.1, 0.2, 0.3], [1, 1, 1])
    as_int = SimpleNamespace(size=224, image_mean=None, image_std=None)
    assert common.image_settings(SimpleNamespace(image_processor=as_int)) == ((224, 224), [0.5] * 3, [0.5] * 3)


def real_processor():
    """A real TrOCRProcessor + RobertaTokenizer built offline from a tiny vocabulary."""
    from transformers import RobertaTokenizer, TrOCRProcessor, ViTImageProcessor
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for c in CHARS:
        vocab[c] = len(vocab)
    ip = ViTImageProcessor(size={"height": 32, "width": 32}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    return TrOCRProcessor(image_processor=ip, tokenizer=RobertaTokenizer(vocab=vocab, merges=[]))


def test_end_to_end_with_real_processor_classes(tmp_path):
    """Same flow as a real run, but offline: real tokenizer/processor classes, tiny random model."""
    try:
        proc = real_processor()
    except Exception as e:          # library API differs from what this test builds
        pytest.skip(f"cannot build a local TrOCRProcessor: {e}")
    data = tmp_path / "RxHandBD"; _dataset(data)
    splits = tmp_path / "s.csv"; make_splits.build_splits(data, splits, 0.10)

    def loader(_id):
        torch.manual_seed(0)
        return tiny_model(), proc

    best = T.main(["--name", "real", "--epochs", "1", "--batch", "4", "--accum", "2", "--limit-train", "16",
                   "--device", "cpu", "--data-dir", str(data), "--splits", str(splits),
                   "--out-dir", str(tmp_path / "ck")], loader=loader)
    assert (best / "processor_config.json").exists() and (best / "model.safetensors").exists()

    model, reloaded = common.load_finetuned(best, "cpu")            # default TrOCRProcessor, offline
    size, mean, std = common.image_settings(reloaded)
    assert size == (32, 32)
    out = common.predict(model, reloaded.tokenizer, torch.rand(2, 1, 128, 128), size, mean, std, bs=1, max_new_tokens=5)
    assert len(out) == 2 and all(isinstance(s, str) for s in out)
