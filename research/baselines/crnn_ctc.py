"""Plug-in recogniser for a trained CRNN+CTC checkpoint (Stage 3).

    $env:CRNN_CHECKPOINT = "research/checkpoints/crnn_aug_best.pt"      # PowerShell
    python -m research.eval.run_baseline research.baselines.crnn_ctc --split val

The results file is named after the checkpoint, so different runs never overwrite each other.
"""
import os
from pathlib import Path

NAME = "crnn_ctc"


def load():
    global NAME
    import torch
    from research.crnn.model import greedy_decode, load_checkpoint, pil_to_tensor, standardise

    path = Path(os.environ.get("CRNN_CHECKPOINT", "research/checkpoints/crnn_ctc_best.pt"))
    if not path.exists():
        raise SystemExit(f"Checkpoint not found: {path}. Train first or set CRNN_CHECKPOINT.")
    NAME = path.stem.replace("_best", "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, charset, _ = load_checkpoint(path, dev)

    @torch.no_grad()
    def recognise(img):
        x = standardise(pil_to_tensor(img).unsqueeze(0).to(dev))
        texts, confs = greedy_decode(model(x), charset)
        return texts[0], round(confs[0], 4)

    return recognise
