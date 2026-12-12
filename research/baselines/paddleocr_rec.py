"""Stage 2 baseline: PaddleOCR text recognition on the whole crop.

Detection is skipped: each image is already one word or line crop.
Needs: pip install paddlepaddle paddleocr. Output format of PaddleOCR
varies by version; check the first few predictions in the results CSV.
"""
import numpy as np

NAME = "paddleocr_rec"


def load():
    import os
    os.environ.setdefault("FLAGS_use_mkldnn", "0")  # oneDNN breaks on Windows CPU

    from importlib import import_module
    paddleocr = import_module("paddleocr")
    PaddleOCR = paddleocr.PaddleOCR
    ocr = PaddleOCR(lang="en", use_textline_orientation=False,
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    enable_mkldnn=False)

    def recognise(img):
        arr = np.array(img.convert("RGB"))
        result = ocr.predict(arr)
        if not result:
            return ""
        texts = result[0].get("rec_texts", []) if isinstance(result[0], dict) else []
        scores = result[0].get("rec_scores", []) if isinstance(result[0], dict) else []
        if not texts:
            return ""
        best = max(range(len(texts)), key=lambda i: scores[i] if scores else 0)
        conf = float(scores[best]) if scores else ""
        return (texts[best], conf)
    return recognise
