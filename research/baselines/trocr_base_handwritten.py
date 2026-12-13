"""Stage 2 baseline: TrOCR base, off-the-shelf handwritten checkpoint.

Model: microsoft/trocr-base-handwritten (no fine-tuning).
Confidence = exp(mean token log-probability), between 0 and 1.
Needs: pip install transformers torch sentencepiece.
"""
MODEL_ID = "microsoft/trocr-base-handwritten"
NAME = "trocr_base_handwritten"


def load():
    import math
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).eval()

    def recognise(img):
        pixels = processor(images=img.convert("RGB"), return_tensors="pt").pixel_values
        with torch.no_grad():
            out = model.generate(pixels, max_new_tokens=32, output_scores=True,
                                 return_dict_in_generate=True)
        text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
        # Greedy decoding gives no sequences_scores, so average the chosen tokens' log-probs.
        logp = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        conf = math.exp(float(logp.mean())) if logp.numel() else 0.0
        return (text, conf)
    return recognise
