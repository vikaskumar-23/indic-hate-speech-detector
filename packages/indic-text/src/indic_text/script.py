"""Writing-script detection from Unicode code point ranges.

Script is exact, unlike language: Hindi and Marathi share Devanagari, and short
comments are too short to tell them apart reliably.
"""

import unicodedata
from typing import Literal

Script = Literal["Latin", "Devanagari", "Bengali", "Other"]

# Order matters: it is the tie-break when two scripts have equal letter counts.
_RANGES: dict[Script, tuple[tuple[int, int], ...]] = {
    "Devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "Bengali": ((0x0980, 0x09FF),),
    "Latin": ((0x0041, 0x024F),),
}


def _script_of(ch: str) -> Script | None:
    if unicodedata.category(ch)[0] not in "LM":
        return None
    code = ord(ch)
    for script, ranges in _RANGES.items():
        if any(low <= code <= high for low, high in ranges):
            return script
    return None


def detect_script(text: str) -> Script:
    """Return the script with the most letters (and vowel signs) in ``text``."""
    counts: dict[Script, int] = dict.fromkeys(_RANGES, 0)
    for ch in text:
        script = _script_of(ch)
        if script is not None:
            counts[script] += 1
    best = max(counts, key=lambda script: counts[script])
    return best if counts[best] else "Other"
