"""Persian text normalization and tokenization.

Normalization is applied identically to documents and queries so that
Arabic-script variants (ي/ك), tatweel (کشیدگی), diacritics and digit
scripts do not break lexical matching. The original text is always kept
for display; only the indexed/queried form is normalized.
"""
from __future__ import annotations

import re
import unicodedata

_CHAR_MAP = {
    "ي": "ی",  # Arabic yeh -> Persian yeh
    "ى": "ی",
    "ك": "ک",  # Arabic kaf -> Persian kaf
    "ة": "ه",
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    "ۀ": "ه",
    "‌": " ",  # ZWNJ -> space for tokenization consistency
    "ـ": "",  # tatweel / keshideh
}
_DIGITS = {}
for i in range(10):
    _DIGITS[chr(0x06F0 + i)] = str(i)  # Persian digits ۰-۹
    _DIGITS[chr(0x0660 + i)] = str(i)  # Arabic-Indic digits ٠-٩
_CHAR_MAP.update(_DIGITS)

_DIACRITICS = re.compile(r"[ً-ٰٟ]")
_TOKEN_RE = re.compile(r"[0-9a-zA-Z_À-ÿ؀-ۿ]+")

# Small Persian stopword set used for overlap/grounding calculations only.
STOPWORDS = {
    "از", "به", "در", "که", "را", "با", "برای", "این", "آن", "است", "می‌شود",
    "می شود", "شود", "شده", "های", "ها", "یک", "چه", "چگونه", "چطور", "آیا",
    "چقدر", "چند", "کی", "کجا", "من", "ما", "شما", "او", "آنها", "اگر", "یا",
    "و", "تا", "بر", "بی", "هر", "هم", "نیز", "باید", "می", "نمی", "خواهد",
    "دارند", "دارد", "دارم", "هست", "هستند", "بود", "باشد", "باشند", "کرد",
    "کنم", "کنید", "می‌کنم", "می‌کنید", "لطفا", "لطفاً", "بگویید", "بگو",
    "چیست", "کدام", "چه‌قدر", "وقتی", "زمانی", "درباره", "مورد", "طبق",
}


_TRANSLATE = {ord(k): v for k, v in _CHAR_MAP.items()}


def normalize_text(text: str) -> str:
    """Normalize Persian/Arabic script variants; keep meaning intact."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATE)
    text = _DIACRITICS.sub("", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Tokenize normalized text into word/number tokens."""
    return _TOKEN_RE.findall(normalize_text(text))


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords and single characters (for overlap scoring)."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]
