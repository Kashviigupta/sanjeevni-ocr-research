"""Plug-in recogniser for a TrOCR checkpoint fine-tuned with research.trocr.train.

    $env:TROCR_CHECKPOINT = "research/checkpoints/trocr_ft_best"      # PowerShell
    python -m research.eval.run_baseline research.baselines.trocr_finetuned --split val

Loads fully offline from the checkpoint folder. The results file is named after the folder.
"""
import os
from pathlib import Path

NAME = "trocr_finetuned"


def load():
    global NAME
    import torch
    from research.crnn.model import pil_to_tensor
    from research.trocr.common import image_settings, load_finetuned, predict

    path = Path(os.environ.get("TROCR_CHECKPOINT", "research/checkpoints/trocr_ft_best"))
    if not path.exists():
        raise SystemExit(f"Checkpoint folder not found: {path}. Train first or set TROCR_CHECKPOINT.")
    NAME = path.name.replace("_best", "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_finetuned(path, dev)
    size, mean, std = image_settings(processor)

    def recognise(img):
        x = pil_to_tensor(img).unsqueeze(0).to(dev)
        return predict(model, processor.tokenizer, x, size, mean, std, bs=1)[0]
    return recognise
