"""Fine-tune TrOCR on the shared RxHandBD split.

    python -m research.trocr.train --name trocr_ft --max-steps 3      # memory probe first
    python -m research.trocr.train --name trocr_ft                    # full run
    python -m research.trocr.train --name trocr_ft_s1 --seed 1

Trains on split=train, picks the best epoch on split=val, never reads test.
Memory: fp32 weights + bf16 autocast + gradient checkpointing + Adafactor (tiny optimiser
state). On a 4 GB GPU run the --max-steps 3 probe first; if it runs out of memory add
--freeze-encoder or lower --batch (raise --accum to keep the same effective batch).
Checkpoints go to research/checkpoints/<name>_best/ (git-ignored).
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from research.crnn.model import augment, pil_to_tensor
from research.eval.normalize import normalize_label
from research.trocr.common import (encode_labels, ensure_special_ids, image_settings, load_hub,
                                   predict, prepare_pixels, score_preds)

DEFAULT_DATA = Path("research/datasets/RxHandBD")
DEFAULT_SPLITS = Path("research/splits/rxhandbd_splits.csv")
DEFAULT_OUT = Path("research/checkpoints")


def load_images(rows, data_dir, device):
    return torch.stack([pil_to_tensor(Image.open(Path(data_dir) / r["image_subdir"] / r["image_id"]))
                        for r in rows]).to(device)


def make_optimizer(params, name, lr, wd):
    if name == "adafactor":
        try:
            from transformers.optimization import Adafactor
            return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False,
                             warmup_init=False, weight_decay=wd)
        except ImportError:
            print("Adafactor not available in this transformers version; falling back to AdamW")
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def main(argv=None, loader=load_hub):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="trocr_ft")
    ap.add_argument("--model", default="microsoft/trocr-base-handwritten")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=5e-5, help="untuned starting value")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--optim", choices=["adafactor", "adamw"], default="adafactor")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--eval-batch", type=int, default=16, help="batch size when generating on validation")
    ap.add_argument("--max-label-tokens", type=int, default=32)
    ap.add_argument("--max-steps", type=int, help="stop after N optimiser steps and print peak memory (probe)")
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    if dev == "cpu":
        print("WARNING: CPU training of TrOCR is extremely slow.")

    model, processor = loader(a.model)
    tok = processor.tokenizer
    ids = ensure_special_ids(model, tok)
    print("special tokens: " + ", ".join(f"{k}={v} ({src})" for k, (v, src) in ids.items())
          + f" | parameters {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    size, mean, std = image_settings(processor)
    print(f"image size {size} | mean {mean} | std {std}")

    if a.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    model.to(dev)
    model.config.use_cache = False
    if dev == "cuda":
        enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
        enable()

    with open(a.splits, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    if a.limit_train:
        tr = tr[:a.limit_train]
    print(f"train {len(tr)} | val {len(va)} | image size {size} | augment {a.augment}"
          f" | freeze_encoder {a.freeze_encoder} | optimiser {a.optim}")

    x_tr, x_va = load_images(tr, a.data_dir, dev), load_images(va, a.data_dir, dev)
    tr_text = [r["label_norm"] for r in tr]
    longest = max(len(ids) for ids in tok(tr_text).input_ids)
    max_len = min(longest, a.max_label_tokens)
    y_tr = encode_labels(tok, tr_text, max_len).to(dev)
    print(f"longest training label: {longest} tokens (using {max_len})")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params, a.optim, a.lr, a.wd)
    steps_per_epoch = (len(tr) + a.batch * a.accum - 1) // (a.batch * a.accum)
    total = max(1, steps_per_epoch * a.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)) if s >= warm
        else (s + 1) / warm)

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_dir, log_path = out_dir / f"{a.name}_best", out_dir / f"{a.name}_log.csv"
    best, bad, step = float("inf"), 0, 0
    step_times = []
    amp = dev == "cuda"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with open(log_path, "w", newline="") as lf:
        lw = csv.writer(lf)
        lw.writerow(["epoch", "train_loss", "val_cer_all", "val_exact_all", "val_cer_unseen", "val_exact_unseen", "seconds"])
        for ep in range(1, a.epochs + 1):
            t0 = t_last = time.perf_counter(); model.train()
            perm = torch.randperm(len(tr)).tolist()
            total_loss, n_loss, micro = 0.0, 0, 0
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(perm), a.batch):
                idx = perm[i:i + a.batch]
                x = x_tr[idx]
                if a.augment:
                    x = augment(x)
                px = prepare_pixels(x, size, mean, std)
                # cache_enabled=False: don't keep a second (bf16) copy of all weights, saves ~0.7 GB
                with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
                    loss = model(pixel_values=px, labels=y_tr[idx]).loss
                (loss / a.accum).backward()
                total_loss += loss.item(); n_loss += 1; micro += 1
                if micro % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    step += 1
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    now = time.perf_counter(); step_times.append(now - t_last); t_last = now
                    if a.max_steps and step >= a.max_steps:
                        print(f"probe done: {step} optimiser steps, last loss {loss.item():.3f}")
                        if dev == "cuda":
                            gib = 1024 ** 3
                            tot = torch.cuda.get_device_properties(0).total_memory / gib
                            print(f"GPU memory: peak allocated {torch.cuda.max_memory_allocated() / gib:.2f} GiB, "
                                  f"peak reserved {torch.cuda.max_memory_reserved() / gib:.2f} GiB, card total {tot:.2f} GiB")
                        warm = step_times[1:] or step_times
                        per = sum(warm) / len(warm)
                        print(f"time per optimiser step (after the first): {per:.1f}s -> about "
                              f"{per * steps_per_epoch / 60:.1f} min per epoch of training, plus validation")
                        return None
            if micro % a.accum:                      # leftover micro-batches at the end of an epoch
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

            preds = predict(model, tok, x_va, size, mean, std, bs=a.eval_batch, beams=a.beams)
            m = score_preds([r["label_norm"] for r in va], [normalize_label(p) for p in preds],
                            [r["slice"] for r in va])
            lw.writerow([ep, round(total_loss / n_loss, 4), round(m["all"]["cer"], 4), round(m["all"]["exact"], 4),
                         round(m["unseen"]["cer"], 4), round(m["unseen"]["exact"], 4), round(time.perf_counter() - t0, 1)])
            lf.flush()
            flag = ""
            if m["all"]["cer"] < best:
                best, bad, flag = m["all"]["cer"], 0, "  <- best"
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                (best_dir / "meta.json").write_text(json.dumps({"epoch": ep, "val": m, "args": vars(a)}, indent=2))
            else:
                bad += 1
            print(f"ep {ep:2d} loss {total_loss / n_loss:6.3f} | val CER {m['all']['cer']:.3f} exact {m['all']['exact']:.1%}"
                  f" | unseen CER {m['unseen']['cer']:.3f} exact {m['unseen']['exact']:.1%}"
                  f" | {time.perf_counter() - t0:5.0f}s{flag}")
            if bad >= a.patience:
                print(f"no improvement for {a.patience} epochs: stopping")
                break
    print(f"\nbest checkpoint: {best_dir}\nlog: {log_path}")
    return best_dir


if __name__ == "__main__":
    main()
