"""Write Devanagari Hindi the way people type it in English letters ("मस्त है रे" -> "mast hai re").

Used to make romanised copies of Hindi training rows for data version v3, because the real
romanised training data is mostly Roman Urdu. The rules are simple and deliberate:

- letters map to their common chat spelling (ख kh, छ chh, ड़ d, ज़ z, श and ष sh);
- the inherent vowel "a" after a consonant is dropped at the end of a word and in the middle
  where Hindi speakers drop it (V C a C V -> V C C V), so कमला is "kamla", not "kamala";
- frequent words get the spellings people actually use (है: hai, h, he; नहीं: nahi, nhi);
- ``romanise(text, rng)`` with a random generator picks among spelling variants, so copies of
  different rows do not all spell a word the same way.
"""

import random
import re

VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ॲ": "e",
}  # fmt: skip
MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}  # fmt: skip
CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s",
    "ह": "h", "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "फ़": "f", "ड़": "d", "ढ़": "rh",
    "य़": "y",
}  # fmt: skip
NUKTA, VIRAMA = "\u093c", "\u094d"
# Anusvara, chandrabindu, visarga, danda, double danda.
SIGNS = {"\u0902": "n", "\u0901": "n", "\u0903": "h", "\u0964": ".", "\u0965": "."}
DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}

# Common words and the spellings seen in Hindi chat.
LEXICON = {
    "है": ["hai", "h", "he"], "हैं": ["hain", "hai", "h"], "नहीं": ["nahi", "nhi", "nahin"],
    "बहुत": ["bahut", "bohot", "bahot"], "क्या": ["kya", "kia"], "अच्छा": ["accha", "acha", "achha"],
    "अच्छी": ["acchi", "achi"], "मैं": ["main", "mai", "me"], "में": ["mein", "me", "mai"],
    "हूँ": ["hu", "hoon"], "हूं": ["hu", "hoon"], "यार": ["yaar", "yar"], "भाई": ["bhai", "bhaai"],
    "और": ["aur", "or"], "तो": ["to", "toh"], "क्यों": ["kyu", "kyun", "kyon"],
    "कैसे": ["kaise", "kese"], "थे": ["the", "thay"], "था": ["tha"], "भी": ["bhi", "b"],
    "हो": ["ho"], "को": ["ko"], "की": ["ki"], "के": ["ke", "k"], "से": ["se", "sy"],
    "पर": ["par", "pe", "pr"], "मुझे": ["mujhe", "muje"], "तुम": ["tum"], "आप": ["aap", "ap"],
}  # fmt: skip
# Letter-level spelling choices people make (long vowels written short, v or w, ph or f).
VARIANTS = [("aa", "a"), ("ee", "i"), ("oo", "u"), ("v", "w"), ("ph", "f"), ("chh", "ch")]


def _letters(word: str) -> list[tuple[str, str]]:
    """Split a Devanagari word into (kind, roman) units: kind is C (consonant with its vowel
    still to decide), V (vowel), or O (anything else)."""
    units: list[tuple[str, str]] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if i + 1 < len(word) and word[i + 1] == NUKTA and ch + NUKTA in CONSONANTS:
            ch, i = ch + NUKTA, i + 1
        if ch in CONSONANTS:
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt == VIRAMA:
                units.append(("O", CONSONANTS[ch]))
                i += 2
                continue
            if nxt in MATRAS:
                units += [("O", CONSONANTS[ch]), ("V", MATRAS[nxt])]
                i += 2
                continue
            units.append(("C", CONSONANTS[ch]))  # inherent vowel, decided below
        elif ch in VOWELS:
            units.append(("V", VOWELS[ch]))
        elif ch in MATRAS:  # a vowel sign with no consonant before it (typo in the source)
            units.append(("V", MATRAS[ch]))
        elif ch in SIGNS:
            units.append(("O", SIGNS[ch]))
        else:
            units.append(("O", DIGITS.get(ch, ch)))
        i += 1
    return units


def _word(word: str) -> str:
    units = _letters(word)
    if not any(kind == "C" for kind, _ in units):
        return "".join(roman for _, roman in units)
    keep = [True] * len(units)  # whether a C unit keeps its inherent "a"
    # Word-final schwa goes, unless the word is a single consonant ("न" -> "na").
    if units[-1][0] == "C" and len(units) > 1:
        keep[-1] = False
    # Medial deletion, right to left: V C [a] C V -> V C C V.
    for j in range(len(units) - 2, 0, -1):
        if units[j][0] != "C" or not keep[j]:
            continue
        before_vowel = units[j - 1][0] == "V" or (units[j - 1][0] == "C" and keep[j - 1])
        if j + 1 >= len(units):
            continue
        kind, roman = units[j + 1]
        if kind == "C":  # next consonant keeps its own inherent vowel
            after_has_vowel = keep[j + 1]
        elif kind == "O" and roman.isalpha():  # next consonant carries a vowel sign
            after_has_vowel = j + 2 < len(units) and units[j + 2][0] == "V"
        else:
            after_has_vowel = False
        if before_vowel and after_has_vowel:
            keep[j] = False
    out = []
    for (kind, roman), k in zip(units, keep, strict=True):
        out.append(roman + ("a" if kind == "C" and k else ""))
    return "".join(out)


def romanise(text: str, rng: random.Random | None = None) -> str:
    """Romanise every Devanagari word; other text is left as it is. With ``rng``, pick among
    the common spellings of frequent words and apply a few letter-level variants."""

    def one(match: re.Match) -> str:
        word = match.group(0)
        if word in LEXICON:
            return rng.choice(LEXICON[word]) if rng else LEXICON[word][0]
        roman = _word(word)
        if rng:
            # Chat usually writes a final long vowel short: "tooti", "bharat ka".
            if roman.endswith(("ee", "aa")) and len(roman) > 3 and rng.random() < 0.7:
                roman = roman[:-1]
            for long, short in VARIANTS:
                if long in roman and rng.random() < 0.3:
                    roman = roman.replace(long, short)
        return roman

    return re.sub(r"[\u0900-\u097f]+", one, text)
