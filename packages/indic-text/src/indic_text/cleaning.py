"""Unicode-safe text normalisation, shared by training and serving.

Devanagari and Bengali vowel signs (matras) are Unicode combining marks, not
letters, so the usual ``[^\\w\\s]`` punctuation filter deletes them. Nothing
here strips punctuation: the transformer tokenizer handles it.
"""

import html
import re
import unicodedata

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION = re.compile(r"@[A-Za-z0-9_]+")
_CHAR_RUN = re.compile(r"(.)\1{3,}", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")
# ZWJ and ZWNJ change how Indic conjuncts are written, so they are part of the text.
_JOINERS = {"\u200c", "\u200d"}


def _drop_invisible(text: str) -> str:
    chars = []
    for ch in text:
        category = unicodedata.category(ch)
        if category == "Cc":
            chars.append(" ")
        elif category != "Cf" or ch in _JOINERS:
            chars.append(ch)
    return "".join(chars)


def clean_text(text: str) -> str:
    """Return the model input for a raw comment.

    Unescapes HTML, applies NFKC (folds look-alike letters such as mathematical
    bold), removes URLs and @mentions, drops invisible format characters except
    ZWJ/ZWNJ, caps runs of a repeated character at three and collapses
    whitespace. May return an empty string.
    """
    # Invisible characters go first so they cannot hide a link or a mention.
    text = _drop_invisible(unicodedata.normalize("NFKC", html.unescape(text)))
    text = _MENTION.sub(" ", _URL.sub(" ", text))
    text = _CHAR_RUN.sub(r"\1\1\1", text)
    return _WHITESPACE.sub(" ", text).strip()


def match_key(text: str) -> str:
    """Return a key that is equal for texts differing only in case, digits,
    punctuation, emoji, links or spacing. Used for duplicate detection."""
    chars = []
    for ch in clean_text(text).casefold():
        category = unicodedata.category(ch)
        if category[0] in "LM":
            chars.append(ch)
        elif category != "Cf":
            chars.append(" ")
    return _WHITESPACE.sub(" ", "".join(chars)).strip()


def has_letters(text: str) -> bool:
    """True if the text has at least one letter in any script. Text that is only emoji,
    digits, punctuation or (after `clean_text`) links and mentions gives a model nothing to
    judge, so it should not be scored."""
    return any(unicodedata.category(ch).startswith("L") for ch in text)
