"""Shared helpers for fine-tuning and running TrOCR on RxHandBD word crops.

Images are kept as 128x128 grayscale tensors, upsampled on the GPU to the size the
checkpoint expects (384x384 for TrOCR-base) and normalised with the checkpoint's own
mean/std. Training and inference use this same path, so they always agree.
"""
import numpy as np
import torch
import torch.nn.functional as F

from research.eval.metrics import per_sample


def _dim(size, key):
    """Read one size field from a plain dict or from a SizeDict-style object."""
    if isinstance(size, dict):
        return size.get(key)
    return getattr(size, key, None)


def image_settings(processor):
    """(height, width), mean, std taken from the checkpoint's image processor."""
    ip = processor.image_processor
    size = getattr(ip, "size", None)
    if isinstance(size, (int, float)):
        h = w = int(size)
    else:
        h = _dim(size, "height") or _dim(size, "shortest_edge") or 384
        w = _dim(size, "width") or h
    mean = list(getattr(ip, "image_mean", None) or [0.5] * 3)
    std = list(getattr(ip, "image_std", None) or [0.5] * 3)
    return (int(h), int(w)), mean, std


def prepare_pixels(x, size, mean, std):
    """x: (B,1,H,W) floats in [0,1] -> (B,3,h,w) normalised pixel values."""
    x = x.expand(-1, 3, -1, -1)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def encode_labels(tokenizer, texts, max_len):
    """Token ids padded with -100 so padding is ignored by the loss."""
    ids = tokenizer(list(texts), padding="max_length", max_length=max_len, truncation=True).input_ids
    t = torch.tensor(ids, dtype=torch.long)
    t[t == tokenizer.pad_token_id] = -100
    return t


@torch.no_grad()
def predict(model, tokenizer, x_gray, size, mean, std, bs=32, max_new_tokens=32, beams=1):
    """x_gray: (N,1,128,128) floats in [0,1] on the model's device -> list of strings."""
    model.eval()
    dev = x_gray.device
    amp = dev.type == "cuda"
    out = []
    for i in range(0, len(x_gray), bs):
        px = prepare_pixels(x_gray[i:i + bs], size, mean, std)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            ids = model.generate(pixel_values=px, max_new_tokens=max_new_tokens,
                                 num_beams=beams, use_cache=True)
        out += tokenizer.batch_decode(ids, skip_special_tokens=True)
    return out


def score_preds(refs_norm, preds_norm, slices):
    """Corpus CER and exact match for all words and for the unseen slice."""
    out = {}
    for name, keep in (("all", lambda s: True), ("unseen", lambda s: s == "unseen")):
        st = np.array([per_sample(r, p) for r, p, s in zip(refs_norm, preds_norm, slices) if keep(s)], dtype=float)
        out[name] = {"n": len(st),
                     "cer": float(st[:, 0].sum() / st[:, 1].sum()) if len(st) else float("nan"),
                     "exact": float(st[:, 2].mean()) if len(st) else float("nan")}
    return out


SPECIAL_IDS = ("pad_token_id", "decoder_start_token_id", "eos_token_id")


def ensure_special_ids(model, tokenizer):
    """Make sure model.config carries the special token ids that forward(labels=...) reads.

    Newer transformers versions keep them on the decoder / generation config only, which
    makes forward(labels=...) fail. Look them up (top-level, decoder, generation config,
    tokenizer, in that order), copy them to the top-level config and return where each came from.
    """
    cfg = model.config
    fallback = {"pad_token_id": tokenizer.pad_token_id,
                "decoder_start_token_id": tokenizer.cls_token_id,
                "eos_token_id": getattr(tokenizer, "sep_token_id", None)}
    found = {}
    for name in SPECIAL_IDS:
        val, src = getattr(cfg, name, None), "config"
        if val is None:
            val, src = getattr(cfg.decoder, name, None), "decoder config"
        if val is None:
            val, src = getattr(model.generation_config, name, None), "generation config"
        if val is None:
            val, src = fallback[name], "tokenizer"
        setattr(cfg, name, val)
        found[name] = (val, src)
    return found


def load_hub(model_id):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    return VisionEncoderDecoderModel.from_pretrained(model_id), TrOCRProcessor.from_pretrained(model_id)


def load_finetuned(path, device, processor_cls=None):
    """Load a checkpoint folder written by research.trocr.train (works offline)."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    model = VisionEncoderDecoderModel.from_pretrained(path).to(device).eval()
    processor = (processor_cls or TrOCRProcessor).from_pretrained(path)
    return model, processor
