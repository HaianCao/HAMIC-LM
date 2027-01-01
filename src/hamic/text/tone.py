"""One tone-mark position for the open syllables oa, oe and uy.

Vietnamese has two conventions for these syllables when nothing follows them: the old one
puts the mark on the second vowel (``hoá``, ``khoẻ``, ``thuỷ``), the new one on the first
(``hóa``, ``khỏe``, ``thủy``). Both are correct and readers treat them as the same word, but
a tokenizer gives each its own id. In the ViSyl held-out sample (3,000 documents, 1/1/2027)
9% of these syllables used the old convention (996 against 10,589), so this module moves the
mark to the first vowel, the majority form.

Only the two-vowel syllable at the end of a word changes. A following letter means a closed
or longer syllable (``hoàng``, ``khuyến``, ``ngoáy``, ``khuỷu``), where both conventions
already agree, and ``qu`` + ``y`` (``quý``) is a consonant cluster plus one vowel, so it is
left alone. Every replacement keeps the number of characters, so offsets computed on the
result are valid on the original text (NER labels, QA answer spans). Both precomposed (NFC)
and decomposed (NFD) input are handled.
"""

from __future__ import annotations

import functools
import re
import unicodedata

__all__ = ["normalize_tone_placement"]

_TONES = "\u0300\u0301\u0309\u0303\u0323"  # grave, acute, hook above, tilde, dot below
_PAIRS = {"o": "aeAE", "O": "aeAE", "u": "yY", "U": "yY"}


@functools.cache
def _tables() -> tuple[re.Pattern[str], dict[str, str], re.Pattern[str], re.Pattern[str]]:
    composed: dict[str, str] = {}
    for first, seconds in _PAIRS.items():
        for second in seconds:
            for tone in _TONES:
                old = first + unicodedata.normalize("NFC", second + tone)
                new = unicodedata.normalize("NFC", first + tone) + second
                composed[old] = new
    # One character class instead of 60 alternatives: 5.7x faster (6.6 -> 37M characters/s
    # on the held-out sample, same output). A class match that is not a pair (``oỳ``) is
    # left as it is by the lookup.
    seconds = "".join(sorted({old[1] for old in composed}))
    nfc = re.compile(f"(?<![qQ])[oOuU][{seconds}](?![^\\W_])")
    nfd = re.compile(f"(?<![qQ])([oO][aeAE]|[uU][yY])([{_TONES}])(?![^\\W_])")
    marks = re.compile(f"[{_TONES}]")
    return nfc, composed, nfd, marks


def normalize_tone_placement(text: str) -> str:
    """Return ``text`` with old-style ``oà``/``oè``/``uỳ`` marks moved to the first vowel.

    >>> normalize_tone_placement("hoá học, khoẻ, thuỷ, quý, hoàng")
    'hóa học, khỏe, thủy, quý, hoàng'
    """
    nfc, composed, nfd, marks = _tables()
    text = nfc.sub(lambda m: composed.get(m.group(), m.group()), text)
    if marks.search(text) is None:  # no combining tone mark: not NFD, nothing more to do
        return text
    return nfd.sub(lambda m: m.group(1)[0] + m.group(2) + m.group(1)[1], text)
