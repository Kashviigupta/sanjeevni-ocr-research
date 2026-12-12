"""Stage 2 baseline: Tesseract with its default settings (no tuning).

Needs the tesseract program installed. Set TESSERACT_CMD if it is not on PATH.
"""
import os

NAME = "tesseract_default"


def load():
    import pytesseract
    if os.environ.get("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

    def recognise(img):
        return pytesseract.image_to_string(img).strip()
    return recognise
