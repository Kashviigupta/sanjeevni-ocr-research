"""EXAMPLE ONLY: shows the plug-in format with Tesseract (single-line mode).

The real Stage 2 baselines (tuned Tesseract, PaddleOCR, off-the-shelf TrOCR) should be
separate files that copy this shape. Needs the Tesseract program installed; set the
environment variable TESSERACT_CMD to its full path if it is not on PATH.
"""
import os

NAME = "example_tesseract_psm7"


def load():
    import pytesseract
    if os.environ.get("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

    def recognise(img):
        return pytesseract.image_to_string(img, config="--psm 7").strip()
    return recognise
