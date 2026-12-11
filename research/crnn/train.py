"""Train the CRNN+CTC recogniser on the shared RxHandBD split.

    python -m research.crnn.train --name crnn_base
    python -m research.crnn.train --name crnn_aug --augment

Trains on split=train, selects the best epoch on split=val, never touches test.
Checkpoints go to research/checkpoints/ (git-ignored).
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from research.crnn.model import (BLANK, CRNN, Charset, augment, greedy_decode, pil_to_tensor,
                                 save_checkpoint, standardise)
from research.eval.metrics import per_sample

DEFAULT_DATA = Path("research/datasets/RxHandBD")
DEFAULT_SPLITS = Path("research/splits/rxhandbd_splits.csv")
DEFAULT_OUT = Path("research/checkpoints")


def load_split(rows, data_dir, device):
    imgs = torch.stack([pil_to_tensor(Image.open(Path(data_dir) / r["image_subdir"] / r["image_id"]))
                        for r in rows]).to(device)
    return imgs, [r["label_norm"] for r in rows], [r["slice"] for r in rows]


@torch.no_grad()
def evaluate(model, imgs, labels, slices, charset, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(imgs), bs):
        logits = model(standardise(imgs[i:i + bs]))
        preds += greedy_decode(logits, charset)[0]
    out = {}
    for name, keep in (("all", lambda s: True), ("unseen", lambda s: s == "unseen")):
        st = np.array([per_sample(l, p) for l, p, s in zip(labels, preds, slices) if keep(s)], dtype=float)
        out[name] = {"n": len(st),
                     "cer": float(st[:, 0].sum() / st[:, 1].sum()) if len(st) else float("nan"),
                     "exact": float(st[:, 2].mean()) if len(st) else float("nan")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="crnn_ctc")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--augment", action="store_true", help="random affine + brightness/contrast")
    ap.add_argument("--patience", type=int, default=12, help="stop after N epochs without improvement")
    ap.add_argument("--select", choices=["all", "unseen"], default="all", help="val slice used to pick the best epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, help="use only N training images (smoke test)")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))

    with open(a.splits, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    if a.limit_train:
        tr = tr[:a.limit_train]
    charset = Charset.from_labels(r["label_norm"] for r in tr)
    print(f"train {len(tr)} | val {len(va)} | characters {len(charset.chars)}")

    x_tr, y_tr, _ = load_split(tr, a.data_dir, dev)
    x_va, y_va, s_va = load_split(va, a.data_dir, dev)
    enc = [charset.encode(s) for s in y_tr]

    model = CRNN(len(charset)).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | augment: {a.augment}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{a.name}_best.pt"
    log_path = out_dir / f"{a.name}_log.csv"
    best, bad = float("inf"), 0
    with open(log_path, "w", newline="") as lf:
        lw = csv.writer(lf)
        lw.writerow(["epoch", "train_loss", "val_cer_all", "val_exact_all", "val_cer_unseen", "val_exact_unseen", "seconds"])
        for ep in range(1, a.epochs + 1):
            t0 = time.perf_counter(); model.train()
            perm = torch.randperm(len(tr)).tolist()
            total, nb = 0.0, 0
            for i in range(0, len(perm), a.batch):
                idx = perm[i:i + a.batch]
                x = x_tr[idx]
                if a.augment:
                    x = augment(x)
                x = standardise(x)
                tgt = torch.tensor([c for j in idx for c in enc[j]], dtype=torch.long)
                tl = torch.tensor([len(enc[j]) for j in idx], dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    logits = model(x)
                lp = F.log_softmax(logits.float(), -1).permute(1, 0, 2)          # (T,B,C)
                il = torch.full((len(idx),), lp.shape[0], dtype=torch.long)
                loss = F.ctc_loss(lp, tgt, il, tl, blank=BLANK, zero_infinity=True)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); sched.step()
                total += loss.item(); nb += 1
            m = evaluate(model, x_va, y_va, s_va, charset)
            crit = m[a.select]["cer"]
            lw.writerow([ep, round(total / nb, 4), round(m["all"]["cer"], 4), round(m["all"]["exact"], 4),
                         round(m["unseen"]["cer"], 4), round(m["unseen"]["exact"], 4), round(time.perf_counter() - t0, 1)])
            lf.flush()
            flag = ""
            if crit < best:
                best, bad, flag = crit, 0, "  <- best"
                save_checkpoint(best_path, model, charset,
                                {"epoch": ep, "val": m, "args": vars(a), "select": a.select})
            else:
                bad += 1
            print(f"ep {ep:3d} loss {total / nb:6.3f} | val CER {m['all']['cer']:.3f} exact {m['all']['exact']:.1%}"
                  f" | unseen CER {m['unseen']['cer']:.3f} exact {m['unseen']['exact']:.1%}"
                  f" | {time.perf_counter() - t0:4.1f}s{flag}")
            if bad >= a.patience:
                print(f"no improvement for {a.patience} epochs: stopping")
                break
    print(f"\nbest checkpoint: {best_path}\nlog: {log_path}")
    return best_path


if __name__ == "__main__":
    main()
