"""One shared rule for cleaning labels and predictions before they are compared."""
import re
import unicodedata

_EDGE = " \t\r\n.,;:!?'\"`()[]{}<>"


def normalize_label(text) -> str:
    """Lowercase, collapse spaces, strip spaces and punctuation at both ends.

    Inner characters are kept, so 'm-lucas 10' and '5% dns' are unchanged.
    'Napa.' -> 'napa'.   '  Clavusef   SW ' -> 'clavusef sw'.
    """
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"\s+", " ", t).strip(_EDGE)
    return re.sub(r"\s+", " ", t)
