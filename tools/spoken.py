"""VoiceAI's spoken replies (step 3, 8 Nov 2026): the text each clip in the phone app says, written by Python from
data/brief.json. No AI writes any wording.

A clip says the same facts as the written reply it stands for (tools/agent_replies.py), shorter, in sentences that
sound right read aloud. Every figure, date, store, product and rep name comes from the brief. The only numbers added
here are counts: how many lines or stores a clip leaves out ("and 6 more lines"), and a day's calls ("6 calls"), as the
written replies give them.

Clip names, as agreed with the app (tools/build_app_data.py): audio-<who>-<what>. <who> is the rep's login, lower
case, with "@" and "." as "-"; <what> is <store key>-<section> (lower case), rep-<answer> or route-<yyyymmdd>. A
store's clips are under every rep who can open it: its owner and the rep whose KPI report has it. The brief names the
owner rather than "you" on such stores, so the text is the same for both.

The text-to-speech engine (tts.py in VOICEAI_TTS_HOME, Kokoro) says the figures: its normaliser turns "€1,031.89",
"−11.2%" and "Tue 20 Oct" into words, then applies the pronunciation lexicon. So this module keeps figures as digits,
with € and %, and does only the text-level work the engine doesn't (course correction, 8 Nov 2026):
- speakable(text): store codes, markdown, emoji and links out; "·" and brackets; "−" to "minus"; abbreviations (POG,
  MSL, EPOS, SKU, w/c, mg, street words) and the few things the engine reads wrongly (see speakable).
- section_text, brief_text, rep_text and route_text: one clip's text.
- clip_texts and clip_records: every clip for a brief. store_scope "planned" covers the stores on the two-week plan,
  and every store of a rep with no dated plan (the Multiples team); "all" covers every store each rep can open. A
  record's "say" is its text: the engine applies the lexicon.
- load_lexicon and lexicon_entries_for: config/pronunciations.csv, the one pronunciation list, and the entries a text
  uses (the audio build hashes them, so a changed pronunciation re-makes only the clips that use it).

`py tools\\spoken.py` prints the counts: clips by kind, words, and minutes of speech at 165 words a minute.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEF = ROOT / "data" / "brief.json"
LEXICON = ROOT / "config" / "pronunciations.csv"

CLIP_PREFIX, MAX_CLIP_NAME = "audio-", 80
# Each store section as a clip name spells it, and the brief's tile section it reads (store_lookup.REPLY_TITLES, in
# order). "brief" is the whole store, as when a store is opened.
SECTIONS = {"brief": "Brief", "before": "Before", "call": "Call", "priorities": "Priorities", "lastvisit": "LastVisit",
            "kpis": "KPIs", "talk": "Talk", "tills": "Tills", "corerange": "CoreRange", "sales": "Sales",
            "gaps": "Gaps"}
ALL_SECTIONS = tuple(SECTIONS)
# A rep's own answers (brief sms[].sections), and the first line of each written reply (store_lookup.REPLIES).
REP_ANSWERS = {"scorecard": "Scorecard", "leaderboard": "Leaderboard", "tillgaps": "TillGaps", "coregaps": "CoreGaps"}
REP_TITLES = {"scorecard": "Your KPIs", "leaderboard": "League table",
              "tillgaps": "Your stores without Product A at the tills", "coregaps": "Your core range gap stores"}
REP_EMPTY = "No figures for you in this build."
ROUTE_TITLE = "Your calls"
NOT_SET_UP = "Not set up in field system yet"
SCOPES = ("planned", "all")
WORDS_PER_MINUTE = 165
# Words at most: a store's brief (20 to 40 seconds), one section, a rep's answer or calls.
BRIEF_WORDS, SECTION_WORDS, REP_WORDS = 110, 120, 130
SECTION_LINES, BEFORE_LINES, CHECK_LINES, ACTIONS, GAP_STORES, ROUTE_CALLS = 5, 3, 3, 3, 5, 8
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
            "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
            "nineteenth", "twentieth")
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")

# ---- speakable(): the brief's wording as it should be said -----------------------------------------------------------
UNITS = {"mg": ("milligram", "milligrams"), "ml": ("millilitre", "millilitres"), "kg": ("kilogram", "kilograms"),
         "g": ("gram", "grams")}
# Street and place words in field system store names that the TTS engine reads wrongly ("Rd" as "R D"); "St" is
# Street or Saint (_SAINT_RE). Checked against Kokoro's G2P on 8 Nov 2026.
NAME_WORDS = {"Rd": "Road", "Ave": "Avenue", "Sq": "Square", "Tce": "Terrace", "Ct": "Court", "Pk": "Park",
              "Lr": "Lower", "Upr": "Upper", "Nth": "North", "Ctr": "Centre", "Mnt": "Mount", "Ltd": "Limited",
              "Ss": "Service Station", "Sc": "Shopping Centre"}
# Phrases said differently, before any other rule. "(product EPOS)" would be said "product till sales" straight
# after "till sales"; "BANNERC" (the wholesaler on orders) is Bannerc.
PHRASES = (("till sales (product EPOS)", "till sales"), ("BANNERC", "Bannerc"))
# Words that start a line or headline without being a name: lower case after a colon or a comma ("Distribution gaps:
# nothing out"). Names (Product A, Bannerc, Tuesday) keep their capital.
COMMON_STARTS = frozenset({"agreed", "all", "at", "change", "contact", "core", "end", "get", "in", "last", "lost",
                           "new", "no", "not", "nothing", "off", "order", "out", "quick", "refused", "since", "stores",
                           "target", "till", "top", "wholesaler", "you", "your"})

_NEWLINE_RE = re.compile(r"\s*\n+\s*")
_BULLET_RE = re.compile(r"(?m)^\s*(?:#+|[-*•])\s+")
_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
_URL_RE = re.compile(r"\bhttps?://\S+|\bwww\.\S+")
_MARK_RE = re.compile(r"(?<![^\W_])[_*]+|[_*]+(?![^\W_])")
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2190-\u21FF\uFE00-\uFE0F\u200D\u20E3]")
_CODE_RE = re.compile(r"\s*\(\s*(?:STO|NEW)\d+\s*\)|\b(?:STO|NEW)\d+\b")
_TERMS = ((re.compile(r"(?<![\w/])[Ww]/[Cc](?![\w/])"), "week commencing"),
          (re.compile(r"\bPOGs\b"), "planograms"), (re.compile(r"\bPOG\b"), "planogram"),
          (re.compile(r"\bMSL\b"), "M S L"), (re.compile(r"\bEPOS\b"), "till sales"),
          (re.compile(r"\bSKUs\b"), "lines"), (re.compile(r"\bSKU\b"), "line"),
          (re.compile(r"\s*&\s*"), " and "))
# The brief writes minus as U+2212 ("−€526", "−11.2%"). The engine says "minus €526" as it says "−€526", but a "−"
# before a plain number not at all, so every sign becomes a word.
_MINUS_RE = re.compile(r"\u2212\s?(?=[€\d])")
_PLUS_RE = re.compile(r"(?<![\w+])\+\s?(?=[€\d])")
_PLUS_AFTER_RE = re.compile(r"(?<=\d)\+(?![\d\w])")                # "50+ Woman" -> "50 plus Woman"
_POINT_ZERO_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\.0+(?![\d.])")   # the engine says "20.0" "point zero"
_UNIT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?(" + "|".join(UNITS) + r")\b")
# Letters and digits run together ("N17", "Dublin8", "8To12"): the engine reads "N17" as "None seven". Not an ordinal.
_SPLIT_RE = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?!(?:st|nd|rd|th)\b)(?=[A-Za-z])")
_RANGE_RE = re.compile(r"(?<![\w.,-])(\d+)\s*(?:[-\u2013]|To)\s*(\d+)(?![\d.,-])")   # "4 - 6", "8 To 12" -> "4-6"
_NAME_PHRASES = ((re.compile(r"\bT/a\b"), "trading as"), (re.compile(r"\bInd Est\b"), "Industrial Estate"),
                 (re.compile(r"\bServ Stn\b"), "Service Station"), (re.compile(r"\bS\.c\.(?!\w)"), "Shopping Centre"),
                 (re.compile(r"(?<![\w'.])Co\.?(?=\s+[A-Z][a-z])"), "County"),
                 (re.compile(r"(?<![\w'])No\.?\s+(?=\d)"), "Number "))
# "St" before a name ending in s ("St Johns", "St Mary's") is Saint; otherwise ("Quill St", "Ashby St Brookfield",
# "Quill St Lr") it is Street. True of all 61 store names with "St" on 8 Nov 2026.
_SAINT_RE = re.compile(r"(?<![\w'.])St\.?(?=\s+[A-Z][A-Za-z]*'?s\b)")
_STREET_RE = re.compile(r"(?<![\w'.])St(?:\.(?=\s+[A-Z]))?(?![\w'])")
_NAME_WORDS_RE = re.compile(r"(?<![\w'.])(" + "|".join(sorted(NAME_WORDS, key=len, reverse=True))
                            + r")(?:\.(?=\s+[A-Z]))?(?![\w'])")
_CAPS_RE = re.compile(r"\b[A-Z]{4,}\b")          # "BANNERI" -> "Banneri"; BANNERB, KPI and Bannerq are said as letters
_DASH_RE = re.compile(r"\s+[-\u2013\u2014]\s+")
_SLASH_RE = re.compile(r"(?<=\w)/(?=\w)")        # "97/98" would be "97 out of 98"
_ENTRY_RE = re.compile(r"(\d+)\.\s+(.+?)\s+([\u2212+-]?\d[\d,]*(?:\.\d+)?)")


def _unit(match: re.Match) -> str:
    one, many = UNITS[match.group(2)]
    return f"{match.group(1)} {one if match.group(1) == '1' else many}"


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


_FIRST_WORD_RE = re.compile(r"[A-Za-z]+")


def lower_first(text: str) -> str:
    """The text with its first letter in lower case when its first word is a common word, not a name: "Nothing out" ->
    "nothing out", "Get it back" -> "get it back"; "Product A ..." and "Tuesday ..." are unchanged."""
    found = _FIRST_WORD_RE.match(text)
    return text[0].lower() + text[1:] if found and found.group(0).lower() in COMMON_STARTS else text


def _dots(text: str) -> str:
    """The brief's "·" separator: a sentence break before a part that is its own "label: value" ("here: no · you:
    20%"), otherwise a comma ("€38 a month · New listing")."""
    parts = [part.strip() for part in text.split("·")]
    out = parts[0]
    for part in parts[1:]:
        if not part:
            continue
        if not out:
            out = part
        elif ":" in part:
            out = out.rstrip(" ,;:") + ". " + _capital(part)
        else:
            out = out.rstrip(" ,;:") + ", " + lower_first(part)
    return out


_TIDY = ((re.compile(r"\s+([,.;:!?])"), r"\1"), (re.compile(r",(?:\s*,)+"), ","), (re.compile(r",\s*([.;:!?])"), r"\1"),
         (re.compile(r"([.;:!?])\s*,"), r"\1"), (re.compile(r"[;:]\s*\."), "."), (re.compile(r"\.(?:\s*\.)+"), "."),
         (re.compile(r"([,;:])(?=[^\s\d])"), r"\1 "))
_SPACES_RE = re.compile(r"\s+")
_OPEN_RE, _CLOSE_RE = re.compile(r"\s*\(\s*"), re.compile(r"\s*\)\s*")


def _tidy(text: str) -> str:
    text = _SPACES_RE.sub(" ", text).strip()
    for pattern, said in _TIDY:
        text = pattern.sub(said, text)
    return text.strip(" ,;:")


@lru_cache(maxsize=65536)
def speakable(text: str) -> str:
    """One line of the brief as the engine should get it, deterministically. Figures stay digits, with € and %; the
    engine's normaliser says them ("€1,031.89" -> "one thousand and thirty-one euro and eighty-nine cent", "Tue 20 Oct"
    -> "Tuesday the twentieth of October"). This does the text-level work:
    - links, markdown (** and _), emoji and store codes (STO2071, NEW40, with their brackets) are removed;
    - "−€526" -> "minus €526", "−11.2%" -> "minus 11.2%", "+1.5%" -> "plus 1.5%", "50+" -> "50 plus";
    - "20.0%" -> "20%" (the engine would say "point zero"); no other rounding;
    - "w/c" -> "week commencing", "POG" -> "planogram", "MSL" -> "M S L", "EPOS" -> "till sales", "SKU" -> "line",
      "&" -> "and"; "500mg" -> "500 milligrams" (mg, ml, g, kg); "1st", "2nd", "22nd" are kept;
    - store names: street words ("Rd" -> "Road", "St" -> "Street" or "Saint", NAME_WORDS), "No 50" -> "Number 50",
      words in capitals ("BANNERI") -> "Banneri", letters and digits apart ("N17" -> "N 17", "Dublin8" -> "Dublin 8"),
      number ranges as "4-6" ("4 - 6", "8To12"), "Bannerd/bannerq" -> "Bannerd bannerq";
    - "·" -> a sentence break or a comma (_dots); brackets and " - " -> commas.
    """
    text = str(text or "")
    text = _BULLET_RE.sub("", text)
    text = _NEWLINE_RE.sub(". ", text)
    text = _LINK_RE.sub("", text)
    text = _URL_RE.sub("", text)
    text = text.replace("`", "")
    text = _MARK_RE.sub("", text).replace("_", " ")
    text = _EMOJI_RE.sub("", text)
    text = _CODE_RE.sub("", text)
    for before, after in PHRASES:
        text = text.replace(before, after)
    for pattern, said in _TERMS:
        text = pattern.sub(said, text)
    text = _MINUS_RE.sub("minus ", text).replace("\u2212", "-")
    text = _PLUS_RE.sub("plus ", text)
    text = _PLUS_AFTER_RE.sub(" plus", text)
    text = _POINT_ZERO_RE.sub(r"\1", text)
    text = _UNIT_RE.sub(_unit, text)
    text = _SPLIT_RE.sub(" ", text)
    text = _RANGE_RE.sub(r"\1-\2", text)
    for pattern, said in _NAME_PHRASES:
        text = pattern.sub(said, text)
    text = _SAINT_RE.sub("Saint", text)
    text = _STREET_RE.sub("Street", text)
    text = _NAME_WORDS_RE.sub(lambda m: NAME_WORDS[m.group(1)], text)
    text = _CAPS_RE.sub(lambda m: m.group(0).capitalize(), text)
    text = _DASH_RE.sub(", ", text)
    text = _SLASH_RE.sub(" ", text)
    text = _dots(_tidy(text))
    text = _OPEN_RE.sub(", ", text)
    text = _CLOSE_RE.sub(", ", text)
    return _tidy(text)


# ---- the pronunciation lexicon: config/pronunciations.csv, applied by the engine ------------------------------------
def _fold(text: str) -> str:
    """Accents off, as tts.strip_accents does for letters (Dún Laoghaire = Dun Laoghaire)."""
    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c))


def _lexicon_key(word: str) -> str:
    return re.sub(r"\s+", " ", _fold(word)).strip().lower()


def load_lexicon(path: Path | str = LEXICON) -> dict[str, str]:
    """config/pronunciations.csv (columns Word, Say, Note) as {word: say}, the one pronunciation list. Say is a
    respelling ("Yawl") or phonemes in slashes ("/jˈɔːl/"), as tts.apply_lexicon takes them. A word may be several
    words ("Dun Laoghaire") and is listed once, whatever its case or accents."""
    lexicon: dict[str, str] = {}
    seen: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            word, say = " ".join((row.get("Word") or "").split()), (row.get("Say") or "").strip()
            if not word and not say:
                continue
            if not word or not say:
                raise ValueError(f"{path}, line {number}: a row needs both Word and Say")
            if _lexicon_key(word) in seen:
                raise ValueError(f"{path}, line {number}: {word!r} is already listed as {seen[_lexicon_key(word)]!r}")
            seen[_lexicon_key(word)] = word
            lexicon[word] = say
    return lexicon


@lru_cache(maxsize=32)
def _lexicon_pattern(words: tuple[str, ...]) -> tuple[re.Pattern, dict[str, str]]:
    """The pattern tts.apply_lexicon builds: whole words, any case, longest first, spaces as any white space."""
    keys = {_lexicon_key(word): word for word in words}
    ordered = sorted(keys, key=len, reverse=True)
    alternatives = "|".join(re.escape(key).replace(r"\ ", r"\s+") for key in ordered)
    return re.compile(r"(?<![\w\[/])(" + alternatives + r")(?![\w\]])", re.IGNORECASE), keys


def lexicon_entries_for(text: str, lexicon: dict[str, str] | None) -> dict[str, str]:
    """The lexicon entries the engine will apply to text, {word: say} sorted by word: each word found in the text as
    tts.apply_lexicon finds it (whole words, any case, accents ignored, multi-word keys, longest first in one pass).
    The audio build hashes them with the text, so a changed pronunciation re-makes only the clips that use it."""
    if not lexicon:
        return {}
    pattern, keys = _lexicon_pattern(tuple(sorted(lexicon)))
    found = {keys[_lexicon_key(match.group(1))] for match in pattern.finditer(_fold(text))}
    return {word: lexicon[word] for word in sorted(found)}


def load_spellings(path: Path | str = LEXICON) -> dict[str, str]:
    """The same list's spellings for voices that read text and can't take phonemes (Phonon, 10 Nov 2026): the Spelt
    column where Say is phonemes ("Youghal" as "Yawl"), else Say itself, a respelling ("Bannerc" as "Birche")."""
    spellings: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            word, say = " ".join((row.get("Word") or "").split()), (row.get("Say") or "").strip()
            spelt = (row.get("Spelt") or "").strip() or ("" if say.startswith("/") else say)
            if word and spelt:
                spellings[word] = spelt
    return spellings


def respell(text: str, spellings: dict[str, str] | None) -> str:
    """text with each listed word (found as lexicon_entries_for finds them: whole words, any case, accents ignored,
    longest first) replaced by its spelling; accents are dropped wherever one is found."""
    if not spellings:
        return text
    pattern, keys = _lexicon_pattern(tuple(sorted(spellings)))
    folded = _fold(text)
    if not pattern.search(folded):
        return text
    return pattern.sub(lambda match: spellings[keys[_lexicon_key(match.group(1))]], folded)


# ---- figures said out loud, checked by speech recognition (10 Nov 2026) --------------------------------------------
_FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_UNITS = {"zero": 0, "nought": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def figures(text: str) -> list[str]:
    """The figures in a sentence as digits ("€1,909" as 1909, "0.4%" as 0.4), in order."""
    return [found.replace(",", "") for found in _FIGURE_RE.findall(str(text))]


def figures_missed(said: str, heard: str) -> list[str]:
    """The figures in said that speech recognition didn't hear in heard. It may write small numbers as words
    ("eight", "twenty-eight") or as digits, so both count."""
    words = re.findall(r"[a-z]+(?:-[a-z]+)?|\d[\d,]*(?:\.\d+)?", str(heard).lower())
    found = set()
    for word in words:
        if word[0].isdigit():
            found.add(word.replace(",", ""))
        elif word in _UNITS:
            found.add(str(_UNITS[word]))
        elif word in _TENS:
            found.add(str(_TENS[word]))
        elif "-" in word and word.split("-")[0] in _TENS and word.split("-")[1] in _UNITS:
            tens, units = word.split("-")
            found.add(str(_TENS[tens] + _UNITS[units]))
    return [figure for figure in figures(said) if figure not in found]


def clearest_take(text: str, make, hear, tries: int = 4) -> tuple[int, list[str], bytes, int]:
    """The take of a sentence in which speech recognition hears most of its figures: make(attempt) gives a take's audio
    (attempt 0 the one already made), hear(audio) the words heard. Stops at the first take with none missed; on a tie
    the earlier take stays. (the clearest take's attempt, its figures missed, its audio, takes made)"""
    best: tuple[int, list[str], bytes] | None = None
    made = 0
    for attempt in range(max(1, tries)):
        audio = make(attempt)
        made += 1
        missed = figures_missed(text, hear(audio))
        if best is None or len(missed) < len(best[1]):
            best = (attempt, missed, audio)
        if not missed:
            break
    return best[0], best[1], best[2], made


# ---- one clip's text -------------------------------------------------------------------------------------------------
def word_count(text: str) -> int:
    return len(text.split())


def _sentence(text: str) -> str:
    text = text.strip().rstrip(",;:").strip()
    if not text:
        return ""
    text = _capital(text)
    return text if text[-1] in ".?!" else text + "."


def _join(*parts: str) -> str:
    return " ".join(sentence for sentence in (_sentence(part) for part in parts) if sentence)


def _listed(items: list[str], more: int = 0) -> str:
    """"A, B and C"; with more left out, "A, B, C, and 15 more". Items with commas in them are kept apart by ";"."""
    joint = "; " if any("," in item for item in items) else ", "
    if more:
        return joint.join([*items, f"and {more} more"]) if items else f"{more} more"
    if len(items) < 2:
        return "".join(items)
    return joint.join(items[:-1]) + " and " + items[-1]


def _more(count: int, word: str = "") -> str:
    noun = f" {word}{'' if count == 1 else 's'}" if word else ""
    return f"and {count} more{noun}"


def _ordinal(position: int) -> str:
    if 1 <= position <= len(ORDINALS):
        return ORDINALS[position - 1]
    suffix = "th" if 10 <= position % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(position % 10, "th")
    return f"{position}{suffix}"


def _section_word(section: str) -> str:
    word = str(section).strip().lower()
    if word not in SECTIONS:
        raise ValueError(f"no such section: {section!r} (one of {', '.join(SECTIONS)})")
    return word


def _tile(store: dict, section: str) -> dict | None:
    return next((tile for tile in store.get("tiles") or [] if tile["section"] == section), None)


QUIET_CAPTIONS = (re.compile(r"Most important first"), re.compile(r"Nothing flagged at this store"),
                  re.compile(r"From earlier visits and field system"), re.compile(r"Top action"),
                  re.compile(r"Top \d+ actions, most important first"), re.compile(r"From this store's own figures"))
KPI_NAMES = frozenset({"Product A at the tills", "Core range", "Sales growth"})


def caption_adds_a_fact(tile: dict) -> bool:
    """A tile's caption is said unless it is fixed wording with no fact in it (QUIET_CAPTIONS: the order of the lines,
    where they come from, "All clear" again), or the KPIs tile's list of the KPIs its lines go on to name."""
    caption = str(tile.get("caption") or "").strip()
    if not caption or any(quiet.fullmatch(caption) for quiet in QUIET_CAPTIONS):
        return False
    return not (tile["section"] == "KPIs" and tile["lines"]
                and {part.strip() for part in caption.split("·")} <= KPI_NAMES)


def _tile_head(tile: dict) -> list[str]:
    head = [f"{speakable(tile['title'])}: {lower_first(speakable(tile['headline']))}"]
    if caption_adds_a_fact(tile):
        head.append(speakable(tile["caption"]))
    return head


def not_set_up(store: dict) -> bool:
    """A planned store field system doesn't have (a NEW code): every tile says "Not set up in field system yet"."""
    before = _tile(store, "Before") or {"lines": []}
    return store.get("in_crm") is False or any(line.get("rule") == "crm" for line in before["lines"])


def section_text(store: dict, section: str) -> str:
    """One section of a store (clip <store key>-<section>): the store's name (no code), then the tile's title and
    headline, its caption when it adds a fact, and up to SECTION_LINES of its lines in order, "and N more lines" for the
    rest; fewer lines if that would be over SECTION_WORDS. "brief" is brief_text. "" if the store has no such tile."""
    word = _section_word(section)
    if word == "brief":
        return brief_text(store)
    tile = _tile(store, SECTIONS[word])
    if tile is None:
        return ""
    head = [speakable(store["name"]), *_tile_head(tile)]
    lines = [speakable(line["text"]) for line in tile["lines"]]
    text = ""
    for shown in range(min(SECTION_LINES, len(lines)), -1, -1):
        rest = len(lines) - shown
        text = _join(*head, *lines[:shown], *([_more(rest, "line")] if rest else []))
        if word_count(text) <= SECTION_WORDS:
            break
    return text


def _actions(tile: dict | None) -> list[str]:
    """Priorities in the brief: "Top action: ..." or "Top actions: first, ... Second, ... Third, ..."; with nothing
    listed, the tile's headline (and caption when it adds a fact)."""
    if tile is None:
        return []
    lines = [lower_first(speakable(line["text"])) for line in tile["lines"]][:ACTIONS]
    if len(lines) == 1:
        return [f"Top action: {lines[0]}"]
    if lines:
        return [f"Top actions: first, {lines[0]}", *(f"{ORDINALS[n]}, {line}" for n, line in enumerate(lines[1:], 1))]
    return _tile_head(tile)


def brief_text(store: dict) -> str:
    """A store's spoken brief (clip <store key>-brief, 20 to 40 seconds): its name; Before you go in, the headline and
    up to BEFORE_LINES lines; the call sheet's lines to check (severity 2, up to CHECK_LINES) led by its title, or
    nothing if there are none; the top actions. Over BRIEF_WORDS, the call sheet goes first, then the later Before
    lines, then the later actions. A store not set up in field system just says so."""
    name = speakable(store["name"])
    before = _tile(store, "Before")
    if not_set_up(store):
        said = next((line["text"] for line in (before or {"lines": []})["lines"] if line.get("rule") == "crm"),
                    NOT_SET_UP)
        return _join(name, speakable(said))
    lead = [f"{speakable(before['title'])}: {lower_first(speakable(before['headline']))}"] if before else []
    befores = [speakable(line["text"]) for line in (before or {"lines": []})["lines"]][:BEFORE_LINES]
    call = _tile(store, "Call")
    checks = [speakable(line["text"]) for line in (call or {"lines": []})["lines"] if line["severity"] == 2]
    checks = checks[:CHECK_LINES]
    sheet = [f"{speakable(call['title'])}: {lower_first(checks[0])}", *checks[1:]] if checks else []
    actions = _actions(_tile(store, "Priorities"))
    cuts = [(sheet, len(befores), len(actions))]
    cuts += [([], kept, len(actions)) for kept in range(len(befores), 0, -1)]
    cuts += [([], min(1, len(befores)), kept) for kept in range(len(actions) - 1, 0, -1)]
    text = ""
    for with_sheet, kept_before, kept_actions in cuts:
        text = _join(name, *lead, *befores[:kept_before], *with_sheet, *actions[:kept_actions])
        if word_count(text) <= BRIEF_WORDS:
            break
    return text


def _unbold(text: str) -> str:
    return str(text or "").replace("**", "").replace("__", "")


def _ranking(text: str) -> list[str]:
    """A league table line as said: "Convenience, October 2026: First, Eli Rowe, 180 points. Joint second, Ivo
    Marsh and Gus Penn, 160. Fourth, Cara Quill, 100. Fay Hollis not ranked." The rep's own name is bold
    in the brief; a part that isn't a position, a name and points is said as the line says it."""
    plain = _unbold(text)
    head, colon, body = plain.partition(": ")
    if not colon:
        return [speakable(plain)]
    groups: list[tuple[str | None, list]] = []
    for entry in (part.strip() for part in body.split("·")):
        found = _ENTRY_RE.fullmatch(entry)
        if not found:
            groups.append((None, [entry]))
        elif groups and groups[-1][0] == found.group(1):
            groups[-1][1].append((found.group(2), found.group(3)))
        else:
            groups.append((found.group(1), [(found.group(2), found.group(3))]))
    said, first = [], True
    for position, items in groups:
        if position is None:
            said.append(speakable(items[0]))
            continue
        ordinal = ("joint " if len(items) > 1 else "") + _ordinal(int(position))
        if len({points for _, points in items}) == 1:
            points = speakable(items[0][1]) + (" points" if first else "")
            said.append(f"{ordinal}, {_listed([speakable(name) for name, _ in items])}, {points}")
        else:
            said.append(f"{ordinal}, " + _listed([f"{speakable(name)}, {speakable(points)}" for name, points in items]))
        first = False
    if not said:
        return [speakable(head)]
    return [f"{speakable(head)}: {_capital(said[0])}", *said[1:]]


def _gap_report(title: str, lines: list[dict], as_list: bool) -> str:
    """Till gaps (as_list: names in a list) and core range gaps (each store and its lines a sentence): each fascia's
    count line, its first GAP_STORES stores and "and N more"; then, for till gaps, the stores lost, as many as fit.
    Fewer stores per fascia if that would be over REP_WORDS."""
    groups: list[dict] = []
    lost: list[str] = []
    for line in lines:
        rule = line.get("rule")
        if rule == "lost":
            lost.append(re.sub(r"^\s*Lost:\s*", "", line["text"]))
        elif rule in ("store", "more") and groups:
            if rule == "store":
                groups[-1]["stores"].append(speakable(line["text"]))
            else:
                found = re.search(r"\d+", line["text"])
                groups[-1]["more"] += int(found.group(0)) if found else 0
        else:
            groups.append({"count": speakable(line["text"]), "stores": [], "more": 0})
    text = ""
    for shown in range(GAP_STORES, -1, -1):
        body = []
        for group in groups:
            body.append(group["count"])
            named = group["stores"][:shown]
            rest = len(group["stores"]) - len(named) + group["more"]
            if not named:
                continue
            if as_list:
                body.append(_listed(named, rest))
            else:
                body.extend(named)
                if rest:
                    body.append(_more(rest))
        text = _join(title, *body)
        if word_count(text) <= REP_WORDS:
            break
    lost = [speakable(item) for item in lost]
    for named in range(len(lost), 0, -1):
        rest = len(lost) - named
        candidate = _join(text, "Lost: " + "; ".join([*lost[:named], *([_more(rest)] if rest else [])]))
        if word_count(candidate) <= REP_WORDS:
            return candidate
    return text


def rep_text(rep: dict, answer: str) -> str:
    """A rep's own answer (clip rep-<answer>), from brief sms[].sections:
    - scorecard: the first line (month, points, position) and the per-KPI summary lines (rule "group");
    - leaderboard: the rep's own team's lines (the month and the year to date), as positions and points;
    - tillgaps, coregaps: each fascia's count line, the first 5 stores (with their core lines) and "and N more"."""
    answer = str(answer).strip().lower()
    if answer not in REP_ANSWERS:
        raise ValueError(f"no such answer: {answer!r} (one of {', '.join(REP_ANSWERS)})")
    title = REP_TITLES[answer]
    lines = list((rep.get("sections") or {}).get(REP_ANSWERS[answer]) or [])
    if not lines:
        return _join(title, REP_EMPTY)
    if answer == "scorecard":
        chosen = [lines[0], *(line for line in lines[1:] if line.get("rule") == "group")]
        said = [speakable(line["text"]) for line in chosen]
        text = ""
        for kept in range(len(said), 0, -1):
            text = _join(title, *said[:kept])
            if word_count(text) <= REP_WORDS:
                break
        return text
    if answer == "leaderboard":
        team = f"{rep.get('team') or ''},"
        own = [line for line in lines if _unbold(line["text"]).startswith(team)] or lines
        return _join(title, *(sentence for line in own for sentence in _ranking(line["text"])))
    return _gap_report(title, lines, as_list=answer == "tillgaps")


def day_words(day: str) -> str:
    """"2026-11-09" -> "Monday 9 November"."""
    on = date.fromisoformat(str(day)[:10])
    return f"{DAY_NAMES[on.weekday()]} {on.day} {MONTH_NAMES[on.month - 1]}"


def route_text(calls: list[dict], stores: dict[str, dict], day: str) -> str:
    """A rep's calls on one day (clip route-<yyyymmdd>): "Your calls on Monday 9 November: 6 calls. 1, Bannerc Ardee:
    <its top issue>. 2, ..." with the store's top issue when it is red (severity 2), up to ROUTE_CALLS calls in order,
    then "and N more"; fewer calls named if that would be over REP_WORDS."""
    ordered = sorted(calls, key=lambda call: int(call["order"]))
    count = len(ordered)
    head = f"{ROUTE_TITLE} on {day_words(day)}: {count} call{'' if count == 1 else 's'}"
    items = []
    for call in ordered:
        store = stores.get(call["key"]) or {"name": call["key"], "top_issue": "", "top_issue_severity": 0}
        issue = speakable(store.get("top_issue") or "") if store.get("top_issue_severity") == 2 else ""
        items.append(f"{int(call['order'])}, {speakable(store['name'])}" + (f": {lower_first(issue)}" if issue else ""))
    text = _join(head)
    for named in range(min(ROUTE_CALLS, count), 0, -1):
        rest = count - named
        text = _join(head, *items[:named], *([_more(rest)] if rest else []))
        if word_count(text) <= REP_WORDS:
            break
    return text


# ---- every clip ------------------------------------------------------------------------------------------------------
def who_of(login: str) -> str:
    """A rep's <who>: their login, lower case, with "@" and "." as "-" (as build_app_data.who_of)."""
    return str(login).strip().lower().replace("@", "-").replace(".", "-")


def clip_name(login: str, what: str) -> str:
    return f"{CLIP_PREFIX}{who_of(login)}-{what}"


def openers(store: dict, reps: set[str] | dict) -> list[str]:
    """The reps who can open a store: its owner and the rep whose KPI report has it (when a different rep)."""
    return [rep for rep in dict.fromkeys((store.get("sm"), store.get("kpi_rep"))) if rep and rep in reps]


def scoped_stores(brief: dict, store_scope: str = "planned") -> list[dict]:
    """The stores that get clips. "all": every store. "planned": every store on the two-week plan (brief route), and
    every store a rep with no dated plan (sms[].planned false, the Multiples team) can open."""
    if store_scope not in SCOPES:
        raise ValueError(f"store_scope must be one of {SCOPES}, not {store_scope!r}")
    if store_scope == "all":
        return list(brief["stores"])
    on_plan = {call["key"] for call in brief.get("route") or []}
    unplanned = {rep["sm"] for rep in brief["sms"] if not rep.get("planned")}
    return [store for store in brief["stores"] if store["key"] in on_plan or set(openers(store, unplanned))]


def clip_kind(name: str) -> str:
    """A clip's kind from its name: the store section word, rep-<answer> or route."""
    if re.search(r"-route-\d{8}$", name):
        return "route"
    found = re.search(r"-rep-([a-z]+)$", name)
    if found and found.group(1) in REP_ANSWERS:
        return f"rep-{found.group(1)}"
    return name.rsplit("-", 1)[-1]


def clip_texts(brief: dict, sections=ALL_SECTIONS, store_scope: str = "planned") -> dict[str, str]:
    """Every clip's display text by clip name, sorted: the stores in scope (scoped_stores), each section in sections
    under every rep who can open the store; every rep's four answers; every day each rep has calls."""
    words = [_section_word(section) for section in sections]
    logins = {rep["sm"]: rep["login"] for rep in brief["sms"] if rep.get("login")}
    out: dict[str, str] = {}
    for store in scoped_stores(brief, store_scope):
        who = openers(store, logins)
        if not who:
            continue
        for word in words:
            text = section_text(store, word)
            if text:
                for rep in who:
                    out[clip_name(logins[rep], f"{store['key'].lower()}-{word}")] = text
    for rep in brief["sms"]:
        if rep.get("login"):
            for answer in REP_ANSWERS:
                out[clip_name(rep["login"], f"rep-{answer}")] = rep_text(rep, answer)
    stores = {store["key"]: store for store in brief["stores"]}
    days: dict[tuple[str, str], list[dict]] = {}
    for call in brief.get("route") or []:
        days.setdefault((call["sm"], call["date"]), []).append(call)
    for (rep, day), calls in days.items():
        if rep in logins:
            out[clip_name(logins[rep], "route-" + day.replace("-", ""))] = route_text(calls, stores, day)
    return dict(sorted(out.items()))


def clip_records(brief: dict, sections=ALL_SECTIONS, store_scope: str = "planned") -> dict[str, dict]:
    """For the audio builder: {clip name: {"text": the clip's text, "say": what the engine gets (the same text: the
    engine says the figures and applies the lexicon), "words": words in the text}}, sorted by name; the same brief
    always gives the same records."""
    return {name: {"text": text, "say": text, "words": word_count(text)}
            for name, text in clip_texts(brief, sections, store_scope).items()}


def summary(records: dict[str, dict]) -> dict:
    """Clips by kind, total words and estimated minutes of speech at WORDS_PER_MINUTE."""
    kinds = Counter(clip_kind(name) for name in records)
    words = sum(record["words"] for record in records.values())
    order = [*ALL_SECTIONS, *(f"rep-{answer}" for answer in REP_ANSWERS), "route"]
    return {"clips": len(records), "kinds": {kind: kinds[kind] for kind in order if kinds[kind]}, "words": words,
            "minutes": round(words / WORDS_PER_MINUTE, 1)}


def load_brief(path: Path | str = BRIEF) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoiceAI spoken replies: counts, one clip's text, or every record.")
    parser.add_argument("--brief", default=str(BRIEF), help="the brief (default data/brief.json)")
    parser.add_argument("--scope", choices=(*SCOPES, "both"), default="both")
    parser.add_argument("--show", nargs="*", default=[], help="clip names to print, with their lexicon entries")
    parser.add_argument("--out", help="write the records (scope planned unless --scope all) to this JSON file")
    args = parser.parse_args(argv)
    brief = load_brief(args.brief)
    for scope in (SCOPES if args.scope == "both" else (args.scope,)):
        found = summary(clip_records(brief, store_scope=scope))
        print(f"{scope}: {found['clips']:,} clips, {found['words']:,} words, about {found['minutes']:,} minutes "
              f"of speech at {WORDS_PER_MINUTE} words a minute")
        print("  " + ", ".join(f"{kind} {count:,}" for kind, count in found["kinds"].items()))
    if args.show:
        lexicon = load_lexicon()
        everything = clip_records(brief, store_scope="all")   # a clip's text doesn't depend on the scope
        for name in args.show:
            record = everything.get(name)
            if record is None:
                print(f"\n{name}: no such clip")
                continue
            entries = lexicon_entries_for(record["say"], lexicon)
            print(f"\n{name}: {record['words']} words\n  text: {record['text']}\n  lexicon: "
                  + (", ".join(f"{word} = {say}" for word, say in entries.items()) or "none"))
    if args.out:
        records = clip_records(brief, store_scope="all" if args.scope == "all" else "planned")
        Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n{len(records):,} records written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
