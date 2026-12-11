"""CRNN + CTC word recogniser: shared by training and inference.

Input : 128 x 128 grayscale word image (RxHandBD size), standardised per image.
CNN   : turns it into a sequence of 64 feature columns (time steps).
BiLSTM: reads the sequence left-to-right and right-to-left.
CTC   : lets the network output letters without per-letter position labels.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMG = 128
BLANK = 0  # CTC blank; real characters are 1..N


class Charset:
    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_labels(cls, labels):
        return cls(sorted({c for s in labels for c in s}))

    def encode(self, s):
        return [self.index[c] for c in s if c in self.index]

    def decode_ids(self, ids):
        """Greedy CTC collapse: drop repeats, then drop blanks."""
        out, prev = [], None
        for i in ids:
            if i != prev and i != BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    def __len__(self):
        return len(self.chars) + 1  # + blank


def standardise(x):
    """x: (B,1,H,W) floats in [0,1] -> zero mean, unit std per image (flattens grey backgrounds)."""
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    s = x.std(dim=(1, 2, 3), keepdim=True)
    return (x - m) / (s + 1e-5)


def pil_to_tensor(img: Image.Image):
    """PIL image -> (1,H,W) float in [0,1], grayscale, resized to 128x128 if needed."""
    g = img.convert("L")
    if g.size != (IMG, IMG):
        g = g.resize((IMG, IMG), Image.BICUBIC)
    return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0).unsqueeze(0)


def augment(x, generator=None):
    """Random affine + brightness/contrast on a batch (B,1,H,W) in [0,1]. Runs on x's device."""
    B, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
    ang = r(-4, 4) * np.pi / 180
    shear = r(-0.20, 0.20)
    sx, sy = r(0.90, 1.10), r(0.90, 1.10)
    tx, ty = r(-0.05, 0.05), r(-0.05, 0.05)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos / sx
    theta[:, 0, 1] = (-sin + shear) / sx
    theta[:, 1, 0] = sin / sy
    theta[:, 1, 1] = cos / sy
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    c = r(0.7, 1.3).view(B, 1, 1, 1)
    b = r(-0.10, 0.10).view(B, 1, 1, 1)
    return ((x - mean) * c + mean + b).clamp(0, 1)


def _block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            *_block(1, 64), nn.MaxPool2d(2, 2),            # 64 x 64
            *_block(64, 128), nn.MaxPool2d((2, 1)),        # 32 x 64   (width kept: 64 time steps)
            *_block(128, 256), *_block(256, 256), nn.MaxPool2d((2, 1)),   # 16 x 64
            *_block(256, 256), nn.MaxPool2d((2, 1)),       # 8 x 64
            *_block(256, 256),
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        f = self.cnn(x)                       # (B, 256, 8, 64)
        f = f.mean(dim=2).permute(0, 2, 1)    # (B, 64, 256): average over height -> sequence
        f, _ = self.rnn(f)
        return self.fc(self.drop(f))          # (B, 64, n_classes) raw scores


@torch.no_grad()
def greedy_decode(logits, charset):
    """logits (B,T,C) -> (texts, confidences). Confidence = geometric mean of the
    top probability over the letters emitted (0 if nothing is emitted)."""
    probs = logits.float().softmax(-1)
    top_p, top_i = probs.max(-1)
    texts, confs = [], []
    for ids, ps in zip(top_i.cpu().tolist(), top_p.cpu().tolist()):
        texts.append(charset.decode_ids(ids))
        emitted = [p for k, (i, p) in enumerate(zip(ids, ps))
                   if i != BLANK and (k == 0 or i != ids[k - 1])]
        confs.append(float(np.exp(np.mean(np.log(emitted)))) if emitted else 0.0)
    return texts, confs


def save_checkpoint(path, model, charset, meta):
    torch.save({"state": model.state_dict(), "chars": charset.chars, "meta": meta}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    cs = Charset(ck["chars"])
    model = CRNN(len(cs)).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, cs, ck["meta"]
