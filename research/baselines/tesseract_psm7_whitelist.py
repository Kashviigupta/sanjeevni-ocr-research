"""Stage 2 baseline: Tesseract tuned for one line of text (psm 7).

Only a character whitelist is used (letters, digits, common punctuation).
No drug lexicon, per research/README.md. Set TESSERACT_CMD if needed.
"""
import os

NAME = "tesseract_psm7_whitelist"
CHARS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
         "0123456789 .,-/()%+")


def load():
    import pytesseract
    if os.environ.get("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
    config = f"--psm 7 -c tessedit_char_whitelist={CHARS}"

    def recognise(img):
        return pytesseract.image_to_string(img, config=config).strip()
    return recognise
