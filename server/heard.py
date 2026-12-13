"""What counts as a spoken confirmation. Deterministic, outside the model, and closed by default.

Two command words, confirm and cancel, are recognised in any script. A transcriber that hears the English word
inside a Tamil, Hindi or Kannada sentence often writes it in that script (கன்பார்ம், कन्फर्म, ಕನ್ಫರ್ಮ್). The Indic
scripts share one Unicode layout, so a single table folds all of them to Latin letters and no language needs an
entry of its own for the command words.

Everyday words (aama, haan, sari, ok) are a convenience list for the launch languages. They are not needed for a
new language to work: the single word "confirm" is enough.

Order matters. A turn is a yes only if nothing unrecognised follows the confirming word. In Indian languages the
negation follows the object ("confirm pannaadhe", "confirm mat karo", "confirm maadbeda"), so an unknown trailing
word is treated as a possible "don't" and the gate stays shut. English puts it in front ("don't confirm"), which
the short list of prefix negators covers.
"""
import re
import unicodedata

# --------------------------------------------------------------------------------------------------- romanisation
# Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and Malayalam blocks are laid out alike:
# the same offset inside each 128-character block is the same sound.
_NORTH = {0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00}      # a word-final bare consonant is silent of its vowel
_SOUTH = {0x0B80, 0x0C00, 0x0C80, 0x0D00}
_TAMIL = 0x0B80

_CONS = {
    0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "n",
    0x1A: "ch", 0x1B: "ch", 0x1C: "j", 0x1D: "jh", 0x1E: "n",
    0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n",
    0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
    0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m",
    0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "l", 0x35: "v",
    0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h",
    0x58: "k", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "d", 0x5D: "dh", 0x5E: "f", 0x5F: "y",
}
_VOWEL = {0x05: "a", 0x06: "a", 0x07: "i", 0x08: "i", 0x09: "u", 0x0A: "u", 0x0B: "ru", 0x0D: "e", 0x0E: "e",
          0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au"}
_SIGN = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ru", 0x45: "e", 0x46: "e", 0x47: "e",
         0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au"}
_VIRAMA, _NASAL_MARKS, _VISARGA = 0x4D, (0x01, 0x02), 0x03
_CHILLU = {0x0D7A: "n", 0x0D7B: "n", 0x0D7C: "r", 0x0D7D: "l", 0x0D7E: "l", 0x0D7F: "k"}   # Malayalam only


def _block(ch: str):
    base = ord(ch) & ~0x7F
    return base if base in _NORTH or base in _SOUTH else None


def is_indic(word: str) -> bool:
    return any(_block(c) is not None for c in word)


def romanize(word: str) -> str:
    """Rough Latin letters for a word in any of the nine scripts. Good enough to recognise a loanword."""
    out, bare = [], None                      # bare: block of a consonant still carrying its inherent vowel
    for ch in unicodedata.normalize("NFC", word):
        base = _block(ch)
        if base is None:
            if bare is not None:
                out.append("a")
                bare = None
            out.append(ch.lower())
            continue
        cp, off = ord(ch), ord(ch) - base
        if cp in _CHILLU:
            if bare is not None:
                out.append("a")
            out.append(_CHILLU[cp])
            bare = None
        elif off in _CONS:
            if bare is not None:
                out.append("a")
            out.append(_CONS[off])
            bare = base
        elif off in _SIGN:
            out.append(_SIGN[off])
            bare = None
        elif off == _VIRAMA:
            bare = None
        elif off in _VOWEL:
            if bare is not None:
                out.append("a")
            out.append(_VOWEL[off])
            bare = None
        elif off in _NASAL_MARKS or (off == _VISARGA and base != _TAMIL):
            if bare is not None:
                out.append("a")
            out.append("n" if off in _NASAL_MARKS else "h")
            bare = None
        elif 0x66 <= off <= 0x6F:
            out.append(str(off - 0x66))
        # the nukta, the Tamil aytham and other marks add no letter
    if bare in _SOUTH:
        out.append("a")
    return "".join(out)


# The two command words, as they come out of romanize() whatever the script.
_CONFIRM = re.compile(r"^k[ao]?[nm]a?(?:ph|p|f|b)[aeiou]{0,2}r[aeiou]?[nm](?:a|u|[ae]?d|du|tu)?$")
_CANCEL = re.compile(r"^k(?:a|e|ai|ya|ye)[nm](?:ch|s|c)[aeiu]l(?:a|u|[ae]?d|du)?$")

# ------------------------------------------------------------------------------------------------ everyday words
_YES = set("confirm confirmed yes yeah yep ok okay correct ama seri sari anuppu podu haan han theek thik bhej bhejo "
           "sahi houdu avunu".split())
_YES_RE = re.compile(r"^(a+ma+m?|o+k+(ay|ey|e)?)$")
_YES_PAIRS = {("go", "ahead"), ("send", "it"), ("do", "it"), ("kar", "do"), ("bhej", "do")}
_NO = set("no nope cancel cancelled canceled stop wait illa illai venda vendam vendaam vena venam nahi nahin ruk ruko "
          "beda pannaadhe pannadhe pannaatha pannatha maadbeda".split())
_PREFIX_NO = set("dont not never mat".split())           # negate the word that follows
_FILLER = set("please pls it now the this that request ticket sir madam maam ji da pa ma pannu pannunga pannungo "
              "pannidu pannidunga karo kar do kardo kijiye dijiye hai maadi madi".split())

_YES_NATIVE = set("ஆமா ஆமாம் சரி அனுப்பு ஓகே ஓக்கே हाँ हां ठीक भेज भेजो सही ओके ಹೌದು ಸರಿ ಓಕೆ".split())
_NO_NATIVE = set("வேண்டாம் வேணாம் இல்ல இல்லை பண்ணாதே பண்ணாத பண்ணாதீங்க नहीं रुक रुको ಬೇಡ ಮಾಡಬೇಡ".split())
_PREFIX_NO_NATIVE = {"मत"}
_FILLER_NATIVE = set("பண்ணு பண்ணுங்க பண்ணிடு பண்ணிடுங்க करो कर दो कीजिए दीजिए है जी ಮಾಡಿ".split())
for _s in (_YES_NATIVE, _NO_NATIVE, _PREFIX_NO_NATIVE, _FILLER_NATIVE):
    _s.update({unicodedata.normalize("NFC", w) for w in list(_s)})


def tokens(text: str) -> list[str]:
    """Words of an utterance. Letters, combining marks and digits stay; punctuation and spaces split."""
    out, cur = [], []
    for ch in unicodedata.normalize("NFC", text or ""):
        if ch in "'’" or unicodedata.category(ch)[0] in "LMN":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _kind(tok: str) -> str:
    """Y yes, N no, P a negator for the word after it, F a filler, ? anything else."""
    if is_indic(tok):
        if tok in _YES_NATIVE:
            return "Y"
        if tok in _NO_NATIVE:
            return "N"
        if tok in _PREFIX_NO_NATIVE:
            return "P"
        if tok in _FILLER_NATIVE:
            return "F"
        latin = romanize(tok)
        return "Y" if _CONFIRM.match(latin) else "N" if _CANCEL.match(latin) else "?"
    t = tok.lower().replace("'", "").replace("’", "")
    if t in _YES or _YES_RE.match(t):
        return "Y"
    if t in _NO:
        return "N"
    if t in _PREFIX_NO:
        return "P"
    if t in _FILLER:
        return "F"
    return "?"


def kinds(text: str) -> list[str]:
    toks = tokens(text)
    out = [_kind(t) for t in toks]
    low = [t.lower() for t in toks]
    for i in range(len(toks) - 1):
        if (low[i], low[i + 1]) in _YES_PAIRS and out[i] != "P":
            out[i] = out[i + 1] = "Y"
    return out


def spoken_decision(text: str) -> str:
    """'yes', 'no' or 'none' for what the tech said."""
    ks = kinds(text)
    yes = [i for i, k in enumerate(ks) if k == "Y"]
    no = [i for i, k in enumerate(ks) if k in "NP"]
    if not yes and not no:
        return "none"
    y, n = (yes[-1] if yes else -1), (no[-1] if no else -1)
    if n > y:
        return "no"
    if "?" in ks[y + 1:]:
        return "none"                     # something it does not know follows the confirmation: stay shut
    start = y
    while start > 0 and ks[start - 1] in "YF":
        start -= 1
    if "P" in ks[max(0, start - 2):start]:
        return "no"                       # "don't confirm", "mat confirm karo"
    return "yes"
