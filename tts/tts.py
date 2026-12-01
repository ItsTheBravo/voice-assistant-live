"""VoiceAI spoken replies: local text-to-speech with Kokoro-82M (ONNX, CPU only).

Command line (from this folder):

    .venv\\Scripts\\python.exe tts.py --voice bf_emma --text "Bannerc Ardee. ..." --out x.mp3
    .venv\\Scripts\\python.exe tts.py --voice bm_george --text-file brief.txt --out x.mp3 --wav x.wav
    .venv\\Scripts\\python.exe tts.py --phonemes-only --text "Youghal, Naas, Cobh"
    .venv\\Scripts\\python.exe tts.py --list-voices

Python:

    from tts import synthesise
    result = synthesise("Bannerc Ardee. ...", "bf_emma", r"out\\STO2071.mp3")

Pipeline: text -> normalise() (euro, %, dates, store codes and numbers to words)
-> pronunciation lexicon (respellings or phonemes, lexicon_ie.json by default)
-> British G2P (misaki's GB lexicon + espeak-ng fallback, no spaCy or PyTorch)
-> Kokoro v1.0 ONNX on CPU -> loudness levelling -> MP3 (lameenc, mono, CBR)
and optionally WAV.

Kokoro v1.0 was trained on phonemes from misaki, hexgrad's G2P. kokoro-onnx on
its own feeds raw espeak-ng IPA instead (its README recommends misaki for v1.0).
The full misaki English G2P needs spaCy, which pulls in PyTorch, so the class
BritishG2P below re-implements the parts of misaki.en (Apache-2.0) that work
without it: lexicon lookups, suffix stemming, context for a/an/the/to/in, and
misaki's own espeak-ng fallback for words not in the lexicon. Use g2p="espeak"
for kokoro-onnx's built-in behaviour.
"""

from __future__ import annotations

import argparse
import functools
import importlib.resources
import json
import re
import sys
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_FILES = {
    "fp32": HERE / "models" / "kokoro-v1.0.onnx",
    "int8": HERE / "models" / "kokoro-v1.0.int8.onnx",
}
VOICES_FILE = HERE / "models" / "voices-v1.0.bin"
DEFAULT_LEXICON_FILE = HERE / "lexicon_ie.json"
SAMPLE_RATE = 24_000
BRITISH_VOICES = (
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
)


# --------------------------------------------------------------------------
# Numbers to words (British/Irish English: "one thousand nine hundred and nine")
# --------------------------------------------------------------------------

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"))
_ORDINAL_ENDINGS = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                    "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def number_to_words(n: int) -> str:
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + ("-" + _ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + (" and " + number_to_words(rest) if rest else "")
    for value, name in _SCALES:
        if n >= value:
            head, rest = divmod(n, value)
            words = number_to_words(head) + " " + name
            if not rest:
                return words
            return words + (" and " if rest < 100 else " ") + number_to_words(rest)
    raise AssertionError(n)


def ordinal_words(n: int) -> str:
    words = number_to_words(n)
    stem, last = re.match(r"^(.*?)([a-z]+)$", words).groups()
    if last in _ORDINAL_ENDINGS:
        return stem + _ORDINAL_ENDINGS[last]
    if last.endswith("y"):
        return stem + last[:-1] + "ieth"
    return stem + last + "th"


def year_words(year: int) -> str:
    if 2000 <= year <= 2009 or not 1100 <= year <= 2099:
        return number_to_words(year)
    century, rest = divmod(year, 100)
    if rest == 0:
        return number_to_words(century) + " hundred"
    if rest < 10:
        return number_to_words(century) + " oh " + _ONES[rest]
    return number_to_words(century) + " " + number_to_words(rest)


def digits_words(digits: str) -> str:
    return " ".join("oh" if d == "0" else _ONES[int(d)] for d in digits)


def decimal_words(text: str) -> str:
    whole, _, frac = text.replace(",", "").partition(".")
    words = number_to_words(int(whole or "0"))
    if frac:
        words += " point " + " ".join(_ONES[int(d)] for d in frac)
    return words


# --------------------------------------------------------------------------
# Text normalisation: what the rep should hear, not what the template printed
# --------------------------------------------------------------------------

_MONTHS = {"jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May",
           "jun": "June", "jul": "July", "aug": "August", "sep": "September", "oct": "October",
           "nov": "November", "dec": "December"}
_WEEKDAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday",
             "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}
_MONTH = (r"(?P<month>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
          r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_WEEKDAY = (r"(?:(?P<wday>Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:r(?:s(?:day)?)?)?|"
            r"Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?)\.?,?\s+)?")
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
# after a month name, a bare number is only a day if it ends the phrase or has a year/ordinal:
# "October 17." and "October 17th" are dates, "October 17 days ago" is not
_DAY_AFTER_MONTH = r"(?P<day>\d{1,2})(?:(?:st|nd|rd|th)\b|(?=,?\s+(?:19|20)\d\d\b)|(?=\s*(?:[,.;:!?)]|$)))"
_YEAR = r"(?:,?\s+(?P<year>(?:19|20)\d\d))?"

# Expansions for shorthand that appears in VoiceAI summaries. Case-sensitive.
ABBREVIATIONS = {
    "YoY": "year on year", "WoW": "week on week", "MoM": "month on month",
    "LY": "last year", "TY": "this year", "w/c": "week commencing", "W/C": "week commencing",
    "approx.": "approximately", "approx": "approximately", "e.g.": "for example",
    "i.e.": "that is", "vs.": "versus", "vs": "versus",
    "Tue": "Tuesday", "Tues": "Tuesday", "Thu": "Thursday", "Thur": "Thursday",
    "Thurs": "Thursday", "Fri": "Friday",
}


def _weekday(m: re.Match) -> str:
    wday = m.group("wday")
    return (_WEEKDAYS[wday[:3].lower()] + " ") if wday else ""


def _month(m: re.Match) -> str:
    return _MONTHS[m.group("month")[:3].lower()]


def _year(m: re.Match) -> str:
    return (" " + year_words(int(m.group("year")))) if m.group("year") else ""


def _date_day_month(m: re.Match) -> str:
    # Irish/British reading: "Tuesday the third of November"
    return f"{_weekday(m)}the {ordinal_words(int(m.group('day')))} of {_month(m)}{_year(m)}"


def _date_month_day(m: re.Match) -> str:
    return f"{_weekday(m)}{_month(m)} the {ordinal_words(int(m.group('day')))}{_year(m)}"


def _date_numeric(m: re.Match) -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)
    month_name = list(_MONTHS.values())[month - 1]
    year_part = ""
    if year:
        year_part = " " + year_words(int(year) + (2000 if len(year) == 2 else 0))
    return f"the {ordinal_words(day)} of {month_name}{year_part}"


_CURRENCY = {"€": ("euro", "euro", "cent", "cent"), "£": ("pound", "pounds", "penny", "pence")}
_MULTIPLIERS = {"k": "thousand", "m": "million", "bn": "billion"}


def money_words(number: str, decimals: str | None = None, mult: str | None = None,
                symbol: str = "€", negative: bool = False) -> str:
    """"1,909" -> "one thousand nine hundred and nine euro"; "12.5", mult "k" -> "twelve point five thousand euro"."""
    unit, units, sub, subs = _CURRENCY.get(symbol, _CURRENCY["€"])
    number = number.replace(",", "")
    sign = "minus " if negative else ""
    if mult:
        amount = decimal_words(number + ("." + decimals if decimals else ""))
        return f"{sign}{amount} {_MULTIPLIERS[mult.lower()]} {units}"
    whole = int(number)
    cents = int((decimals or "0")[:2].ljust(2, "0"))
    if whole == 0 and cents:
        return f"{sign}{number_to_words(cents)} {sub if cents == 1 else subs}"
    words = f"{sign}{number_to_words(whole)} {unit if whole == 1 else units}"
    if cents:
        words += f" and {number_to_words(cents)} {sub if cents == 1 else subs}"
    return words


def _money(m: re.Match) -> str:
    return money_words(m.group("num"), m.group("dec"), m.group("mult"), m.group("sym"), bool(m.group("neg")))


def _money_suffix(m: re.Match) -> str:
    return money_words(m.group("num"), m.group("dec"))


def _percent(m: re.Match) -> str:
    sign = {"+": "plus ", "-": "minus ", "\u2212": "minus "}.get(m.group("sign") or "", "")
    return f"{sign}{decimal_words(m.group('num'))} percent"


def _time(m: re.Match) -> str:
    hours, minutes = int(m.group(1)), m.group(2)
    if minutes == "00":
        return f"{number_to_words(hours)} o'clock"
    if minutes.startswith("0"):
        return f"{number_to_words(hours)} oh {_ONES[int(minutes)]}"
    return f"{number_to_words(hours)} {number_to_words(int(minutes))}"


def _iso_date(m: re.Match) -> str:
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)
    return f"the {ordinal_words(day)} of {list(_MONTHS.values())[month - 1]} {year_words(year)}"


# Applied in order; earlier rules turn their numbers into words so later ones skip them.
_NORMALISERS: list[tuple[re.Pattern, object]] = [
    # money: "€1,909" -> "one thousand nine hundred and nine euro", "€12.5k", "1,909 EUR"
    (re.compile(r"(?P<neg>[-\u2212])?(?P<sym>[€£])\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+)"
                r"(?:\.(?P<dec>\d+))?\s?(?P<mult>k|K|m|M|bn)?(?!\w)"), _money),
    (re.compile(r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?\s?(?:EUR|eur)\b"), _money_suffix),
    # percentages and percentage points: "56.4%" -> "fifty-six point four percent"
    (re.compile(r"(?<![\w.])(?P<sign>[-+\u2212])?(?P<num>\d+(?:\.\d+)?)\s?%"), _percent),
    (re.compile(r"(?<![\w.])(?P<sign>[-+\u2212])?(?P<num>\d+(?:\.\d+)?)\s?pp\b"),
     lambda m: _percent(m).replace("percent", "percentage points")),
    # dates: "Tue 3 Nov" -> "Tuesday the third of November"
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), _iso_date),
    (re.compile(rf"\b{_WEEKDAY}(?:the\s+)?{_DAY}\s+(?:of\s+)?{_MONTH}{_YEAR}\b"), _date_day_month),
    (re.compile(rf"\b{_WEEKDAY}{_MONTH}\s+(?:the\s+)?{_DAY_AFTER_MONTH}{_YEAR}"), _date_month_day),
    (re.compile(rf"\b{_MONTH}\s+(?P<year>(?:19|20)\d\d)\b"),
     lambda m: f"{_month(m)} {year_words(int(m.group('year')))}"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b"), _date_numeric),
    # store and product codes: "STO2071" -> "store two oh six six", "AB123" -> "A B one two three"
    (re.compile(r"\b(?:[Ss]tore\s+)?STO[\s-]?(\d+)\b"), lambda m: "store " + digits_words(m.group(1))),
    (re.compile(r"\b([A-Z]{2,5})-?(\d{2,})\b"), lambda m: " ".join(m.group(1)) + " " + digits_words(m.group(2))),
    # times, fractions and ranges: "9:30" -> "nine thirty", "12/40" -> "12 out of 40", "3-4" -> "3 to 4"
    (re.compile(r"\b(\d{1,2}):(\d{2})\b"), _time),
    (re.compile(r"(?<![\w.])(\d+)/(\d+)(?![\w.])"), r"\1 out of \2"),
    (re.compile(r"(?<![\w.])(\d+)\s?[-\u2013]\s?(\d+)(?![\w.])"), r"\1 to \2"),
    # ordinals, decimals, grouped and plain numbers
    (re.compile(r"\b(\d+)(?:st|nd|rd|th)\b"), lambda m: ordinal_words(int(m.group(1)))),
    (re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.]*\d)"), lambda m: decimal_words(m.group(1))),
    (re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?!\d)"),
     lambda m: number_to_words(int(m.group(1).replace(",", "")))),
    (re.compile(r"(?<![\w.])(\d{1,9})(?!\d)"), lambda m: number_to_words(int(m.group(1)))),
    (re.compile(r"\d+"), lambda m: digits_words(m.group(0))),
]

_ABBREVIATION_RE = re.compile(
    r"(?<![\w/])(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True))
    + r")(?![\w/])")


def strip_accents(text: str) -> str:
    keep = {"€", "£", "—", "…", "“", "”", "’", "‘", "–", "\u2212"}
    out = []
    for ch in text:
        if ch in keep or ord(ch) < 128:
            out.append(ch)
        else:
            base = unicodedata.normalize("NFKD", ch)
            out.append("".join(c for c in base if not unicodedata.combining(c)))
    return "".join(out)


def normalise(text: str) -> str:
    """Rewrite numbers, money, dates, percentages and codes as the words to speak."""
    text = strip_accents(text).replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s*&\s*", " and ", text)
    text = _ABBREVIATION_RE.sub(lambda m: ABBREVIATIONS[m.group(1)], text)
    for pattern, repl in _NORMALISERS:
        text = pattern.sub(repl, text)
    return re.sub(r"[ \t]+", " ", text).strip()


# --------------------------------------------------------------------------
# Pronunciation lexicon: {"Youghal": "yawl", "Cobh": "/kˈQv/"}
#   plain value       -> respelling, phonemised like ordinary text
#   value in slashes  -> phonemes used as they are (misaki/Kokoro symbols)
# Keys match whole words, case-insensitively; multi-word keys are allowed.
# --------------------------------------------------------------------------

def load_lexicon(lexicon: dict | str | Path | None = None, use_default: bool = True) -> dict[str, str]:
    merged: dict[str, str] = {}
    if use_default and DEFAULT_LEXICON_FILE.exists():
        merged.update(_read_lexicon(DEFAULT_LEXICON_FILE))
    if isinstance(lexicon, (str, Path)):
        merged.update(_read_lexicon(Path(lexicon)))
    elif lexicon:
        merged.update(lexicon)
    return {k: v for k, v in merged.items() if not k.startswith("_")}


def _read_lexicon(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8-sig") as fh:  # -sig: Notepad and PowerShell often add a BOM
        data = json.load(fh)
    return data.get("entries", data)


def apply_lexicon(text: str, lexicon: dict[str, str]) -> str:
    """Replace lexicon words with respellings or [word](/phonemes/) markup, in one pass."""
    if not lexicon:
        return text
    table = {re.sub(r"\s+", " ", strip_accents(k)).lower(): v for k, v in lexicon.items()}
    keys = sorted(table, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w\[/])(" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in keys) + r")(?![\w\]])",
        re.IGNORECASE)

    def replace(m: re.Match) -> str:
        value = table[re.sub(r"\s+", " ", m.group(1)).lower()]
        if len(value) > 2 and value.startswith("/") and value.endswith("/"):
            return f"[{m.group(1)}]({value})"
        return value

    return pattern.sub(replace, text)


# --------------------------------------------------------------------------
# British G2P: misaki GB lexicon + misaki espeak-ng fallback, without spaCy
# (ported from misaki.en, Apache-2.0, https://github.com/hexgrad/misaki)
# --------------------------------------------------------------------------

PRIMARY, SECONDARY = "ˈ", "ˌ"
STRESSES = SECONDARY + PRIMARY
VOWELS = frozenset("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")
CONSONANTS = frozenset("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
NON_QUOTE_PUNCTS = frozenset(";:,.!?—…")
LEXICON_ORDS = frozenset([39, 45, *range(65, 91), *range(97, 123)])
SYMBOLS = {"%": "percent", "&": "and", "+": "plus", "@": "at"}
_PUNCT_MAP = {"–": "—", "-": "—"}

_G2P_TOKEN = re.compile(r"""
      \[(?P<otext>[^\]]+)\]\(/(?P<ops>[^)/]*)/\)   # [Youghal](/jˈɔːl/) inline phonemes
    | (?P<word>[A-Za-z]+(?:'[A-Za-z]+)*'?)          # words, contractions, possessives
    | (?P<num>\d+(?:[.,]\d+)*)
    | (?P<punct>\s[-–]\s|[.,!?;:…—–"“”()])
    | (?P<space>\s+)
    | (?P<other>.)
""", re.VERBOSE)


def apply_stress(ps: str | None, stress: float | None) -> str | None:
    def restress(ps: str) -> str:
        ips = list(enumerate(ps))
        moves = {i: next(j for j, v in ips[i:] if v in VOWELS) for i, p in ips if p in STRESSES}
        for i, j in moves.items():
            ips[i] = (j - 0.5, ips[i][1])
        return "".join(p for _, p in sorted(ips))

    if ps is None or stress is None:
        return ps
    if stress < -1:
        return ps.replace(PRIMARY, "").replace(SECONDARY, "")
    if stress == -1 or (stress in (0, -0.5) and PRIMARY in ps):
        return ps.replace(SECONDARY, "").replace(PRIMARY, SECONDARY)
    if stress in (0, 0.5, 1) and all(s not in ps for s in STRESSES):
        return ps if all(v not in ps for v in VOWELS) else restress(SECONDARY + ps)
    if stress >= 1 and PRIMARY not in ps and SECONDARY in ps:
        return ps.replace(SECONDARY, PRIMARY)
    if stress > 1 and all(s not in ps for s in STRESSES):
        return ps if all(v not in ps for v in VOWELS) else restress(PRIMARY + ps)
    return ps


def _grow_dictionary(d: dict) -> dict:
    extra = {}
    for k, v in d.items():
        if len(k) < 2:
            continue
        if k == k.lower():
            if k != k.capitalize():
                extra[k.capitalize()] = v
        elif k == k.lower().capitalize():
            extra[k.lower()] = v
    return {**extra, **d}


@functools.lru_cache(maxsize=1)
def _gb_lexicons() -> tuple[dict, dict]:
    import misaki.data

    def load(name: str) -> dict:
        with importlib.resources.files(misaki.data).joinpath(name).open(encoding="utf-8") as fh:
            return _grow_dictionary(json.load(fh))

    return load("gb_gold.json"), load("gb_silver.json")


@dataclass
class _Token:
    kind: str
    text: str
    ps: str = ""


class BritishG2P:
    """Text to Kokoro phonemes the way misaki's British G2P does it, minus spaCy."""

    def __init__(self) -> None:
        from misaki.espeak import EspeakFallback

        self.golds, self.silvers = _gb_lexicons()
        self.fallback = EspeakFallback(british=True)
        self.sources: dict[str, str] = {}  # word -> gold/silver/spelled/stem/rule/espeak/override
        self._last_source = ""

    # misaki Lexicon.get_special_case, without part-of-speech tags
    def _special(self, word: str, future_vowel: bool | None) -> str | None:
        if word in ("a", "A"):
            return "ˈA" if (word == "A" and future_vowel is None) else "ɐ"
        if word in ("an", "An", "AN"):
            return "ɐn"
        if word == "I":
            return SECONDARY + "I"
        if word in ("to", "To", "TO"):
            return {None: self.golds["to"], False: "tə", True: "tʊ"}[future_vowel]
        if word in ("in", "In", "IN"):
            return (PRIMARY if future_vowel is None else "") + "ɪn"
        if word in ("the", "The", "THE"):
            return "ði" if future_vowel is True else "ðə"
        if word in ("used", "Used", "USED"):
            return self.golds["used"]["DEFAULT"]
        return None

    def _nnp(self, word: str) -> str | None:
        ps = [self.golds.get(c.upper()) for c in word if c.isalpha()]
        if not ps or None in ps:
            return None
        head, sep, tail = apply_stress("".join(ps), 0).rpartition(SECONDARY)
        return head + PRIMARY + tail if sep else tail

    def _is_known(self, word: str) -> bool:
        if word in self.golds or word in self.silvers or word in SYMBOLS:
            return True
        if not word.isalpha() or not all(ord(c) in LEXICON_ORDS for c in word):
            return False
        if len(word) == 1:
            return True
        if word == word.upper() and word.lower() in self.golds:
            return True
        return word[1:] == word[1:].upper()

    def _lookup(self, word: str, stress: float | None, future_vowel: bool | None) -> str | None:
        is_acronym = False
        if word == word.upper() and word not in self.golds:
            word = word.lower()
            # misaki asks spaCy whether an all-caps word is a proper noun; short
            # all-caps words in rep briefs are acronyms (FSDU, STO, SKU)
            is_acronym = len(word) <= 4
        ps, source = self.golds.get(word), "gold"
        if ps is None and not is_acronym:
            ps, source = self.silvers.get(word), "silver"
        if isinstance(ps, dict):
            ps = ps["None"] if future_vowel is None and "None" in ps else ps["DEFAULT"]
        if ps is None or (is_acronym and PRIMARY not in ps):
            spelled = self._nnp(word)
            if spelled is not None:
                self._last_source = "spelled"
                return spelled
        self._last_source = source
        return apply_stress(ps, stress)

    def _s(self, stem: str | None) -> str | None:
        if not stem:
            return None
        if stem[-1] in "ptkfθ":
            return stem + "s"
        if stem[-1] in "szʃʒʧʤ":
            return stem + "ɪz"
        return stem + "z"

    def _stem_s(self, word: str, stress, fv) -> str | None:
        if len(word) < 3 or not word.endswith("s"):
            return None
        if not word.endswith("ss") and self._is_known(word[:-1]):
            stem = word[:-1]
        elif (word.endswith("'s") or (len(word) > 4 and word.endswith("es") and not word.endswith("ies"))) \
                and self._is_known(word[:-2]):
            stem = word[:-2]
        elif len(word) > 4 and word.endswith("ies") and self._is_known(word[:-3] + "y"):
            stem = word[:-3] + "y"
        else:
            return None
        return self._s(self._lookup(stem, stress, fv))

    def _ed(self, stem: str | None) -> str | None:
        if not stem:
            return None
        if stem[-1] in "pkfθʃsʧ":
            return stem + "t"
        if stem[-1] == "d":
            return stem + "ɪd"
        if stem[-1] != "t":
            return stem + "d"
        return stem + "ɪd"

    def _stem_ed(self, word: str, stress, fv) -> str | None:
        if len(word) < 4 or not word.endswith("d"):
            return None
        if not word.endswith("dd") and self._is_known(word[:-1]):
            stem = word[:-1]
        elif len(word) > 4 and word.endswith("ed") and not word.endswith("eed") and self._is_known(word[:-2]):
            stem = word[:-2]
        else:
            return None
        return self._ed(self._lookup(stem, stress, fv))

    def _ing(self, stem: str | None) -> str | None:
        if not stem or stem[-1] in "əː":
            return None
        return stem + "ɪŋ"

    def _stem_ing(self, word: str, stress, fv) -> str | None:
        if len(word) < 5 or not word.endswith("ing"):
            return None
        if len(word) > 5 and self._is_known(word[:-3]):
            stem = word[:-3]
        elif self._is_known(word[:-3] + "e"):
            stem = word[:-3] + "e"
        elif len(word) > 5 and re.search(r"([bcdgklmnprstvxz])\1ing$|cking$", word) and self._is_known(word[:-4]):
            stem = word[:-4]
        else:
            return None
        return self._ing(self._lookup(stem, stress, fv))

    def word(self, word: str, future_vowel: bool | None = None) -> tuple[str, str]:
        """Phonemes for one word and where they came from."""
        special = self._special(word, future_vowel)
        if special is not None:
            return special, "rule"
        stress = None if word == word.lower() else (2 if word == word.upper() else 0.5)
        wl = word.lower()
        stems = (self._stem_s, self._stem_ed, self._stem_ing)
        if (len(word) > 1 and word.replace("'", "").isalpha() and word != wl
                and word not in self.golds and word not in self.silvers
                and (word == word.upper() or word[1:] == word[1:].lower())
                and (wl in self.golds or wl in self.silvers or any(fn(wl, stress, future_vowel) for fn in stems))):
            word = wl
        candidates = [word]
        if word.endswith("s'"):
            candidates.append(word[:-2] + "'s")
        if word.endswith("'"):
            candidates.append(word[:-1])
        for candidate in candidates:
            if self._is_known(candidate):
                ps = self._lookup(candidate, stress, future_vowel)
                if ps is not None:
                    return ps, self._last_source
        for fn, st in ((self._stem_s, stress), (self._stem_ed, stress),
                       (self._stem_ing, 0.5 if stress is None else stress)):
            ps = fn(word, st, future_vowel)
            if ps is not None:
                return ps, "stem"
        ps, _ = self.fallback(type("Token", (), {"text": word})())
        return (ps or ""), "espeak"

    def tokens(self, text: str) -> list[_Token]:
        out: list[_Token] = []
        for m in _G2P_TOKEN.finditer(text):
            if m.group("otext") is not None:
                out.append(_Token("override", m.group("otext"), m.group("ops")))
            elif m.group("word") is not None:
                out.append(_Token("word", m.group("word")))
            elif m.group("num") is not None:
                out.append(_Token("num", m.group("num")))
            elif m.group("punct") is not None:
                mark = m.group("punct").strip()
                out.append(_Token("punct", _PUNCT_MAP.get(mark, mark), _PUNCT_MAP.get(mark, mark)))
                if m.group("punct")[-1].isspace():
                    out.append(_Token("space", " "))
            else:
                out.append(_Token("space", " "))  # whitespace and anything unspeakable
        return out

    def __call__(self, text: str) -> str:
        tokens = self.tokens(text)
        future_vowel: bool | None = None
        for tok in reversed(tokens):
            if tok.kind == "word":
                tok.ps, source = self.word(tok.text, future_vowel)
                self.sources[tok.text] = source
            elif tok.kind == "num":
                tok.ps = self(normalise(tok.text))
            elif tok.kind == "override":
                self.sources[tok.text] = "override"
            if tok.kind != "space" and tok.ps:
                for c in tok.ps:
                    if c in VOWELS or c in CONSONANTS or c in NON_QUOTE_PUNCTS:
                        future_vowel = None if c in NON_QUOTE_PUNCTS else (c in VOWELS)
                        break
        out = "".join(" " if tok.kind == "space" else tok.ps for tok in tokens)
        out = re.sub(r"\s+([.,!?;:…)”])", r"\1", out)
        return re.sub(r"\s+", " ", out).strip()


@functools.lru_cache(maxsize=1)
def british_g2p() -> BritishG2P:
    return BritishG2P()


def espeak_phonemes(text: str, engine) -> str:
    """kokoro-onnx's own G2P (raw espeak-ng en-gb), honouring [word](/phonemes/) markup."""
    parts = []
    last = 0
    for m in re.finditer(r"\[([^\]]+)\]\(/([^)/]*)/\)", text):
        if text[last:m.start()].strip():
            parts.append(engine.tokenizer.phonemize(text[last:m.start()], "en-gb"))
        parts.append(m.group(2))
        last = m.end()
    if text[last:].strip():
        parts.append(engine.tokenizer.phonemize(text[last:], "en-gb"))
    return " ".join(p for p in parts if p)


def prepare_text(text: str, lexicon=None, use_default_lexicon: bool = True,
                 normalise_text: bool = True) -> tuple[str, str]:
    """(words to speak, the same with lexicon respellings and [word](/phonemes/) markup)."""
    spoken = normalise(text) if normalise_text else strip_accents(text)
    return spoken, apply_lexicon(spoken, load_lexicon(lexicon, use_default_lexicon))


def phonemes_for(text: str, *, lexicon=None, use_default_lexicon: bool = True,
                 normalise_text: bool = True, g2p: str = "misaki", engine=None) -> str:
    _, marked = prepare_text(text, lexicon, use_default_lexicon, normalise_text)
    if g2p == "espeak":
        return espeak_phonemes(marked, engine or get_engine())
    return british_g2p()(marked)


# --------------------------------------------------------------------------
# Model, audio, files
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def get_engine(model: str = "fp32", threads: int | None = None, allow_spinning: bool = True):
    """Load Kokoro once per process. threads=None lets onnxruntime decide.

    allow_spinning=False stops idle onnxruntime threads busy-waiting, which
    helps when several worker processes share the CPU.
    """
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    path = MODEL_FILES.get(model, Path(model))
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    if not allow_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(VOICES_FILE))


def level(audio: np.ndarray, target_dbfs: float = -18.0, ceiling: float = 0.97) -> np.ndarray:
    """Bring speech to a steady loudness (RMS of voiced 20 ms frames) under a peak ceiling."""
    frame = SAMPLE_RATE // 50
    usable = len(audio) // frame * frame
    if not usable:
        return audio
    rms = np.sqrt((audio[:usable].reshape(-1, frame) ** 2).mean(axis=1))
    voiced = rms[rms > rms.max() * 0.1]
    current = float(np.sqrt((voiced ** 2).mean())) if len(voiced) else 0.0
    peak = float(np.abs(audio).max())
    if current <= 0 or peak <= 0:
        return audio
    gain = min(10 ** (target_dbfs / 20) / current, ceiling / peak)
    return (audio * gain).astype(np.float32)


def encode_mp3(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, kbps: int = 48, quality: int = 5) -> bytes:
    """Mono CBR MP3 through lameenc (LAME), no ffmpeg needed. quality 2 = best, 5 = LAME default, 7 = fastest."""
    import lameenc

    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2").tobytes()
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(kbps)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_out_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(quality)
    return bytes(encoder.encode(pcm) + encoder.flush())


def write_wav(audio: np.ndarray, path: str | Path, sample_rate: int = SAMPLE_RATE) -> None:
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())


@dataclass
class SynthResult:
    mp3_path: Path
    wav_path: Path | None
    audio_seconds: float
    g2p_seconds: float
    inference_seconds: float
    encode_seconds: float
    mp3_bytes: int
    spoken_text: str
    phonemes: str

    @property
    def synth_seconds(self) -> float:
        """Text in to audio out: G2P plus model inference, model already loaded."""
        return self.g2p_seconds + self.inference_seconds

    @property
    def rtf(self) -> float:
        return self.synth_seconds / self.audio_seconds


def synthesise(text: str, voice: str, out_path_mp3: str | Path, speed: float = 1.0,
               lexicon: dict | str | Path | None = None, *, wav_path: str | Path | None = None,
               use_default_lexicon: bool = True, normalise_text: bool = True, g2p: str = "misaki",
               model: str = "fp32", threads: int | None = None, allow_spinning: bool = True,
               kbps: int = 48, level_audio: bool = True) -> SynthResult:
    """Speak `text` with a Kokoro voice and write a mono MP3 (and a WAV if wav_path is given).

    lexicon: extra pronunciations, a dict or a JSON file path, merged over
    lexicon_ie.json (set use_default_lexicon=False to drop the defaults).
    Values are respellings ("yawl") or phonemes in slashes ("/jˈɔːl/").
    """
    engine = get_engine(model, threads, allow_spinning)
    if voice not in engine.voices:
        raise ValueError(f"unknown voice {voice!r}; British voices: {', '.join(BRITISH_VOICES)}")
    started = time.perf_counter()
    spoken, marked = prepare_text(text, lexicon, use_default_lexicon, normalise_text)
    phonemes = espeak_phonemes(marked, engine) if g2p == "espeak" else british_g2p()(marked)
    g2p_done = time.perf_counter()
    audio, sample_rate = engine.create(phonemes, voice=voice, speed=speed, is_phonemes=True)
    inferred = time.perf_counter()
    if level_audio:
        audio = level(audio)
    mp3 = encode_mp3(audio, sample_rate, kbps)
    encoded = time.perf_counter()
    out_path_mp3 = Path(out_path_mp3)
    out_path_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_path_mp3.write_bytes(mp3)
    if wav_path:
        wav_path = Path(wav_path)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(audio, wav_path, sample_rate)
    return SynthResult(out_path_mp3, Path(wav_path) if wav_path else None, len(audio) / sample_rate,
                       g2p_done - started, inferred - g2p_done, encoded - inferred, len(mp3),
                       spoken, phonemes)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="VoiceAI local TTS (Kokoro-82M, ONNX, CPU).")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="text to speak")
    source.add_argument("--text-file", help="UTF-8 file with the text to speak")
    parser.add_argument("--voice", default="bf_emma", help="Kokoro voice, e.g. bf_emma, bm_george")
    parser.add_argument("--out", help="output MP3 path")
    parser.add_argument("--wav", help="also write a WAV here")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--lexicon", help="JSON file of extra pronunciations, merged over lexicon_ie.json")
    parser.add_argument("--no-default-lexicon", action="store_true", help="ignore lexicon_ie.json")
    parser.add_argument("--no-normalise", action="store_true", help="speak the text exactly as written")
    parser.add_argument("--g2p", choices=("misaki", "espeak"), default="misaki",
                        help="misaki = GB lexicon + espeak fallback (default); espeak = kokoro-onnx built-in")
    parser.add_argument("--model", default="fp32", help="fp32 (default), int8, or a path to an .onnx file")
    parser.add_argument("--threads", type=int, help="onnxruntime intra-op threads (default: automatic)")
    parser.add_argument("--kbps", type=int, default=48, help="MP3 bit rate (default 48)")
    parser.add_argument("--show-phonemes", action="store_true", help="print the text and phonemes used")
    parser.add_argument("--phonemes-only", action="store_true", help="print phonemes, write no audio")
    parser.add_argument("--list-voices", action="store_true")
    args = parser.parse_args(argv)

    if args.list_voices:
        voices = get_engine(args.model, args.threads).get_voices()
        print("British:", " ".join(v for v in voices if v in BRITISH_VOICES))
        print("All:", " ".join(voices))
        return 0
    text = Path(args.text_file).read_text(encoding="utf-8-sig") if args.text_file else args.text
    if not text:
        parser.error("give --text or --text-file")
    options = dict(lexicon=args.lexicon, use_default_lexicon=not args.no_default_lexicon,
                   normalise_text=not args.no_normalise, g2p=args.g2p)
    if args.phonemes_only:
        engine = get_engine(args.model, args.threads) if args.g2p == "espeak" else None
        spoken, marked = prepare_text(text, options["lexicon"], options["use_default_lexicon"],
                                      options["normalise_text"])
        print("spoken:  ", spoken)
        if marked != spoken:
            print("lexicon: ", marked)
        print("phonemes:", phonemes_for(text, engine=engine, **options))
        return 0
    if not args.out:
        parser.error("--out is required")
    try:
        result = synthesise(text, args.voice, args.out, args.speed, wav_path=args.wav, model=args.model,
                            threads=args.threads, kbps=args.kbps, **options)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.show_phonemes:
        print("spoken:  ", result.spoken_text)
        print("phonemes:", result.phonemes)
    print(f"wrote {result.mp3_path} ({result.mp3_bytes / 1024:.0f} KB): {result.audio_seconds:.1f} s audio, "
          f"synthesis {result.synth_seconds:.1f} s (RTF {result.rtf:.2f}), mp3 encode {result.encode_seconds:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
