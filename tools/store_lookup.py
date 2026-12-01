"""Deterministic store and question lookup for VoiceAI (the Teams agent, the phone app and the golden set).

The same text and the same tables always give the same answer. There is no fuzzy matching and no AI:

1. Normalise: lower case, drop apostrophes, anything that isn't a letter or digit becomes a space, single spaces.
2. Word map: each word, or pair of words, found in the word map is replaced (dictation slips such as "product_c" ->
   "product_c", short forms such as "bc" -> "bannerc"). A pair is checked before the single word.
3. A store code picks that store outright: a field system code ("STO2071", "sto 2071", "STO0000002071") or the code of
   a planned store not yet in field system ("NEW121").
4. Otherwise every alias found in the text as whole words is a match. The best match is the lowest Kind
   (1 name, 2 fascia + place, 3 place), then the most words, then the longest alias. If the best matches all point
   at one store, that's the answer; if they point at several, the rep picks from up to five (own stores first, then
   next visit, then name). Nothing is ever picked when there's more than one candidate.
   A chain named with a place (the best match is the place word alone, so no store of that chain is there under its
   own name) keeps only the place's stores of that chain (a store's chains are every chain word in its full names:
   "Bannerm Kilkenny" finds "Bannero Bannerm Kilkenny"). If there are none, the message names a chain that isn't in that
   place: "otherchain" lists the asker's own stores in that place to pick from, even if only one ("Bannern Rush" when
   the only Rush store is Bannerc Rush), and "nochain" says none of the asker's stores are there, naming no other
   rep's store. Bannerj and Bannerg are different chains.
   Before matching, a message that only picks a number ("2", "the second one", "2 core range") right after a list
   (candidates or otherchain) opens that store, with the list's question unless the message asks another.
5. The question is the intent phrase found with the most words (then the most characters, then the table order).
   No phrase means the full brief. A named store always wins: if a store (or a candidate list) is found, a rep-level
   phrase ("Bannerc Ardee today") gives that store's matching tile, or the full brief.
6. Follow-up: if no store is named but the rep had a store open, a question about that store ("what's missing?",
   "and the last visit?") answers for it. Only when every word is a question word (from the intent table) or one of
   FOLLOW_UP_WORDS, so "Bannern Swords, what's missing?" (a store the rep can't open) is never answered with the open
   store, and never when a store code is given.
7. Rep-level questions need no store: "my calls" (Route; a day word such as "tomorrow" or "Thursday" picks the day),
   "my KPIs" (Scorecard), "league table" (Leaderboard), "till gaps" (TillGaps), "core range gaps" (CoreGaps),
   "next store" (Next), "calls with gaps" (RouteGaps) and "help". A store question with no store named and none open
   falls back to the rep-level answer where there is one ("how am I doing?" gives the KPIs, "product_a at the tills?"
   the till gap report), under the same every-word-is-a-question-word rule as step 6. next_call() and gap_calls()
   pick the stores for Next and RouteGaps from the rep's planned calls.
8. Locked access: the text is matched against every store, as for anyone; then the asker's lock applies (their own
   stores; everything for owners and managers). Another rep's store, named exactly, is "notyours" (no figures, never
   one of the asker's stores instead); a tie between stores keeps only the asker's own.
9. Calls (step 2 design, part D, 7 Nov 2026). "start call" is a question (intent section CallStart) about the store
   named or open, so it finds its store, and falls back when there's none, exactly like any store question; when it
   opens a store, that's "callstart" (section Call), or "callopen" when that store's call is the one already open (not
   a new start). With a call open (call_store, a store the asker may open), and
   after the store code and a pick from the list just shown (both still win): a message whose words, filler left out
   (CALL_FILLER), are an end phrase ends the call ("callend"); one made of one checklist number, one outcome (its
   words in OUTCOME_WORDS, any of them) and for Agreed at most one date logs that outcome against that line of the
   call's checklist ("outcome"; a number outside the checklist is "none"). Dates (call_command): today, tomorrow, a
   weekday (the next such day after today), or a day and a month either way round ("13 Nov", "November 13th"; this
   year, or next year once the day has passed); none said is the store's next planned visit after today, else a week
   from today. With no call open, at the same point, an end phrase or an outcome is "nocall" (section Call, no store:
   say "start call" first), never a store or a question (8 Nov 2026: "end call" names Bannerd Ashgrove West End).

Every front end implements exactly these steps; tests/test_store_lookup.py and the golden phrase set hold them to it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Iterable, Mapping

KIND_NAME, KIND_FASCIA_PLACE, KIND_PLACE = 1, 2, 3
MAX_CANDIDATES = 5
DEFAULT_SECTION = "Brief"
NO_STORE_SECTIONS = frozenset({"Route", "Help", "Scorecard", "Next", "RouteGaps", "Leaderboard", "TillGaps",
                               "CoreGaps"})
# The status a rep-level question resolves to when no store is named.
NO_STORE_STATUS = {"Route": "route", "Help": "help", "Scorecard": "scorecard", "Next": "next", "RouteGaps": "gaps",
                   "Leaderboard": "leaderboard", "TillGaps": "tillgaps", "CoreGaps": "coregaps"}
# Rep-level answers built into the brief per rep (sms[].sections), keyed by status.
REP_SECTIONS = {"scorecard": "Scorecard", "leaderboard": "Leaderboard", "tillgaps": "TillGaps", "coregaps": "CoreGaps"}
# The tile a rep-level question shows when a store is named ("my KPIs at Bannerd Ardee"); otherwise the brief.
STORE_SECTION_FOR = {"Scorecard": "KPIs", "RouteGaps": "Gaps", "TillGaps": "Tills", "CoreGaps": "CoreRange"}
# A store question with no store named and none open: the rep-level answer it falls back to.
ROUTE_FALLBACK = {"KPIs": "scorecard", "Tills": "tillgaps", "CoreRange": "coregaps", "Gaps": "gaps"}
DAY_WORDS = ("today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MAX_GAP_CALLS = 10
_CODE_RE = re.compile(r" (?:sto ?(\d{1,10})|new(\d{1,6})) ")
FOLLOW_UP_WORDS = frozenset({
    "about", "again", "all", "also", "and", "any", "are", "can", "could", "do", "does", "for", "full", "get", "give",
    "here", "how", "is", "it", "just", "list", "me", "my", "now", "of", "ok", "okay", "please", "see", "show", "so",
    "store", "tell", "that", "then", "there", "this", "to", "us", "was", "we", "were", "what", "whats", "with", "you",
})
# Chains as the builder writes them into aliases (the normalised fascia words, FASCIA_WORDS), with how a reply names
# them. Longest first, then alphabetical: the first one named in a message is the one a reply names. A store's chains
# are every chain word in its full names, so a "Bannero Bannerm" store answers to either (# Bannerj and Bannerg are different chains).
CHAIN_NAMES = {"bannera": "Bannera", "bannerh": "Bannerh", "bannerc": "Bannerc",
               "bannere": "bannere", "bannerf": "Bannerf", "bannerg": "Bannerg", "bannerd": "Bannerd",
               "banneri": "Banneri", "bannerk": "Bannerk", "bannero": "Bannero", "bannern": "Bannern", "bannerl": "Bannerl",
               "bannerm": "Bannerm", "bannerj": "Bannerj", "bannerq": "Bannerq"}
CHAINS = tuple(sorted(CHAIN_NAMES, key=lambda chain: (-len(chain), chain)))
# Picking from the list just shown by its number: "2", "number 2", "the second one",
# "2 core range". "one" counts as 1 only when no other number is said ("the second one" is 2).
PICK_WORDS = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5,
              "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
PICK_FILLER = frozenset({"the", "number", "no", "option", "store", "one", "please", "its", "it"})
# Call commands (step 2 design, part D, 7 Nov 2026). "start call" is asked as the section CallStart (config/intents.csv)
# and answered as "callstart" in section Call.
CALL_START_SECTION = "CallStart"
CALL_SECTION = "Call"
# An outcome's words (prepared): "out of stock" and "not now" are matched by their words ("of" and "now" are filler).
OUTCOME_WORDS = {"fixed": "Fixed", "done": "Fixed", "sorted": "Fixed", "agreed": "Agreed", "agree": "Agreed",
                 "refused": "Refused", "no": "Refused", "declined": "Refused",
                 "out": "Wholesaler out of stock", "stock": "Wholesaler out of stock", "oos": "Wholesaler out of stock",
                 "wholesaler": "Wholesaler out of stock", "not": "Not now", "skip": "Not now", "later": "Not now"}
# Ending the call, as said (each prepared with the word map: "end the call" is "end call").
END_PHRASES = ("end call", "finish call", "call done", "call finished", "end the call")
MONTH_WORDS = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
               "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
               "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12}
# Words a call command may carry besides its number, outcome and date ("number 2 is fixed", "2 agreed with the manager
# for next Friday"). Outcome words and "one" (a number when no other is said) are never filler.
CALL_FILLER = (FOLLOW_UP_WORDS | PICK_FILLER | frozenset({
    "line", "item", "action", "by", "until", "next", "they", "he", "she", "said", "will", "be", "been", "has", "have",
    "had", "yes", "yeah", "manager", "thats", "theyre", "theyve", "weve", "ive"})) - frozenset(OUTCOME_WORDS) - {"one"}
AGREED_DEFAULT_DAYS = 7     # Agreed with no date and no planned visit after today: a week from today
# The day call_command is given to tell a command's kind when resolve has no today (no call open: nothing is logged).
KIND_DAY = date(2026, 1, 1)
_LINE_RE = re.compile(r"[0-9]{1,3}")                 # a checklist number said as digits
_DAY_RE = re.compile(r"([0-9]{1,2})(?:st|nd|rd|th)?")  # the day of a date said with its month ("13", "13th")

# The first line of every reply, the same in the app and the agent (and what agent evaluation checks).
REPLY_TITLES = {"Brief": "Full brief", "Before": "Before you go in", "Call": "Call sheet", "Priorities": "Priorities",
                "LastVisit": "Last visit", "KPIs": "KPIs at this store", "Talk": "Talking points",
                "Tills": "Product A at the tills", "CoreRange": "Core range", "Sales": "Till sales",
                "Gaps": "Distribution gaps"}
REPLIES = {"candidates": "Which store do you mean?", "route": "Your calls",
           "help": "I can show the brief for any of your stores", "none": "I couldn't match that to one of your stores",
           "scorecard": "Your KPIs", "gaps": "Your calls with KPI gaps", "next": "Your next call",
           "leaderboard": "League table", "tillgaps": "Your stores without Product A at the tills",
           "coregaps": "Your core range gap stores", "notyours": "That isn't one of your stores",
           "outsider": "VoiceAI is for the Client ROI field team",
           "otherchain": "There's no {chain} in {place} on your list", "nochain": "There's no {chain} in {place} on your list"}
# One question per section that the intent table maps back to that section. Buttons and chips send "<code> <phrase>",
# so a tap goes through the same lookup as typing.
ASK_PHRASES = {
    "Brief": "what do I need to know", "Before": "before I go in", "Call": "call sheet",
    "Priorities": "what are my priorities", "LastVisit": "what happened last visit", "KPIs": "how am I doing",
    "Talk": "give me talking points", "Tills": "product_a at the tills", "CoreRange": "core range", "Sales": "till sales",
    "Gaps": "what's missing", CALL_START_SECTION: "start call",
}
# The questions a list to pick from can be for: every reply's section, and starting a call ("start call at Rush" lists
# the Rush stores; picking one starts the call there).
PICK_SECTIONS = frozenset(REPLY_TITLES) | {CALL_START_SECTION}


def code_key(prepared_text: str) -> str:
    """The store key a code in the text names ("sto 2071" -> STO2071, "new121" -> NEW121), or ""."""
    found = _CODE_RE.search(prepared_text)
    if not found:
        return ""
    return f"STO{int(found.group(1))}" if found.group(1) else f"NEW{int(found.group(2))}"


def reply_line(status: str, store_key: str = "", store_name: str = "", section: str = DEFAULT_SECTION,
               chain: str = "", place: str = "") -> str:
    if status == "store":
        return f"{store_name} ({store_key}) · {REPLY_TITLES[section]}"
    return REPLIES[status].replace("{chain}", CHAIN_NAMES.get(chain, chain)).replace("{place}", place_name(place))


def place_name(place: str) -> str:
    """A place word as a reply writes it: "rush" -> "Rush" (place words are single, already normalised words)."""
    return place.capitalize()


def chains_in(text: str) -> list[str]:
    """The chains named in prepared text (" ... "), in CHAINS order."""
    return [chain for chain in CHAINS if f" {chain} " in text]


def pick_index(prepared_text: str, intents: Iterable[Mapping], matched: str = "") -> int:
    """The list position a message picks ("2", "the second one", "number 2 core range"), or 0 if it isn't a pick: exactly
    one number (or "one" alone), and every other word a pick filler, a follow-up word or a question word. A number in
    the question phrase that matched (matched: "top 3", "next one") belongs to the question, so it isn't a pick."""
    words = prepared_text.split()
    counted = (prepared_text.replace(f" {matched} ", " ", 1) if matched else prepared_text).split()
    numbers = [PICK_WORDS[word] for word in counted if word in PICK_WORDS and word != "one"]
    if not numbers and "one" in counted:
        numbers = [1]
    if len(numbers) != 1:
        return 0
    allowed = FOLLOW_UP_WORDS | PICK_FILLER | set(PICK_WORDS) | {word for row in intents for word in row["Match"].split(" ")}
    return numbers[0] if all(word in allowed for word in words) else 0


@dataclass(frozen=True)
class CallCommand:
    kind: str           # outcome | callend
    line: int = 0       # outcome: the checklist number said
    outcome: str = ""   # outcome: Fixed | Agreed | Refused | Wholesaler out of stock | Not now
    agreed: str = ""    # outcome Agreed: the day agreed (ISO)


def end_phrases(word_map: Mapping[str, str] | None = None) -> list[str]:
    """END_PHRASES as matching sees them (prepared with the word map), each once, in order."""
    out: list[str] = []
    for phrase in END_PHRASES:
        found = prepared(phrase, word_map or {}).strip()
        if found and found not in out:
            out.append(found)
    return out


def agreed_day(word: str, today: date) -> date:
    """An agreed day said as a day word: today, tomorrow, or a weekday, the next such day after today (so "Friday" said
    on a Friday is a week on)."""
    if word == "today":
        return today
    if word == "tomorrow":
        return today + timedelta(days=1)
    return today + timedelta(days=(DAY_WORDS.index(word) - 3 - today.weekday()) % 7 + 1)


def month_day(month: int, day: int, today: date) -> date | None:
    """An agreed day said with its month: this year, or next year once that day has passed; None if there's no such
    day (31 Nov)."""
    year = today.year + (1 if (month, day) < (today.month, today.day) else 0)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def next_visit_after(visits: Iterable[str], today: date) -> date | None:
    """The first planned visit (ISO dates) after today, or None."""
    later = sorted(day for day in visits if day and day > today.isoformat())
    return date.fromisoformat(later[0]) if later else None


def agreed_default(visits: Iterable[str], today: date) -> date:
    """Agreed with no day said: the store's next planned visit after today, else a week from today."""
    return next_visit_after(visits, today) or today + timedelta(days=AGREED_DEFAULT_DAYS)


def call_command(prepared_text: str, today: date, visits: Iterable[str] = (),
                 word_map: Mapping[str, str] | None = None) -> CallCommand | None:
    """What a message says while a call is open, or None (then it's ordinary text). Filler words (CALL_FILLER) are left
    out first. What's left is the end of the call if it is an end phrase; an outcome if it is one checklist number, the
    words of exactly one outcome and, at most, one date: a day word (today, tomorrow, a weekday) or a month with its day
    just before it, else just after it, among the words left ("13 Nov", "Nov 13", "13th of November"; "2 agreed Nov 20"
    is the 20th); a month with no such day, or a day that doesn't exist, is no command. The number is digits (up to
    three) or a pick word ("two", "second"); "one" counts only when no other number is said. The date is kept for
    Agreed only: none said is the store's next planned visit after today (visits: ISO dates), else a week from today."""
    rest = [word for word in prepared_text.split() if word not in CALL_FILLER]
    if " ".join(rest) in end_phrases(word_map):
        return CallCommand("callend")
    outcomes = {OUTCOME_WORDS[word] for word in rest if word in OUTCOME_WORDS}
    if len(outcomes) != 1:
        return None
    days = [i for i, word in enumerate(rest) if word in DAY_WORDS]
    months = [i for i, word in enumerate(rest) if word in MONTH_WORDS]
    if len(days) + len(months) > 1:
        return None
    said, used = None, set()
    if days:
        said, used = agreed_day(rest[days[0]], today), {days[0]}
    elif months:
        at = months[0]
        day_at = next((i for i in (at - 1, at + 1) if 0 <= i < len(rest) and _DAY_RE.fullmatch(rest[i])), -1)
        if day_at < 0:
            return None
        said = month_day(MONTH_WORDS[rest[at]], int(_DAY_RE.fullmatch(rest[day_at]).group(1)), today)
        if said is None:
            return None
        used = {at, day_at}
    rest = [word for i, word in enumerate(rest) if i not in used and word not in OUTCOME_WORDS]
    if not all(_LINE_RE.fullmatch(word) or word in PICK_WORDS for word in rest):
        return None
    numbers = [int(word) if _LINE_RE.fullmatch(word) else PICK_WORDS[word] for word in rest if word != "one"]
    if not numbers and "one" in rest:
        numbers = [1]
    if len(numbers) != 1:
        return None
    outcome = next(iter(outcomes))
    agreed = (said or agreed_default(visits, today)).isoformat() if outcome == "Agreed" else ""
    return CallCommand("outcome", numbers[0], outcome, agreed)

# Fascia words as the builder writes them into aliases (the normalised display-name prefix).
FASCIA_WORDS = {
    "BANNERC": "bannerc", "BANNERG": "bannerg", "BANNERH": "bannerh", "BANNERF": "bannerf",
    "bannere": "bannere", "BANNERA": "bannera", "BANNERD": "bannerd", "BANNERJ": "bannerj", "BANNERM": "bannerm",
    "BANNERK": "bannerk", "Bannerq": "bannerq", "BANNERL": "bannerl", "BANNERO": "bannero", "BANNERN": "bannern", "BANNERI": "banneri",
}
# Words that never identify a place on their own, and every chain's words: a chain is never a place, so "Bannerp Rush"
# can't find a Bannerp store somewhere else (7 Nov 2026).
PLACE_STOP = frozenset({
    "the", "and", "of", "at", "st", "rd", "road", "street", "main", "post", "office", "service", "station", "top", "oil",
    "village", "vlg", "centre", "center", "shopping", "plaza", "cross", "upper", "lower", "north", "south", "east",
    "west", "new", "old", "store", "stores", "shop", "express", "forecourt", "co", "ltd",
} | {word for fascia in FASCIA_WORDS.values() for word in fascia.split()}
  | {word for chain in CHAIN_NAMES for word in chain.split()})


def normalise(text: str) -> str:
    text = str(text or "").lower().replace("’", "").replace("'", "").replace("‘", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def apply_word_map(words: list[str], word_map: Mapping[str, str]) -> list[str]:
    """Pairs first: a pair in the map becomes its replacement and the pair's second word is dropped; otherwise the
    single word is replaced if it's in the map. Exactly what the Power Fx and flow versions do."""
    out: list[str] = []
    for i, word in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else ""
        prv = words[i - 1] if i > 0 else ""
        if nxt and f"{word} {nxt}" in word_map:
            out.append(word_map[f"{word} {nxt}"])
        elif prv and f"{prv} {word}" in word_map:
            continue
        else:
            out.append(word_map.get(word, word))
    return [word for word in " ".join(out).split(" ") if word]


def prepared(text: str, word_map: Mapping[str, str]) -> str:
    """The text as matching sees it: normalised, word-mapped, with a space at each end."""
    return " " + " ".join(apply_word_map(normalise(text).split(" ") if normalise(text) else [], word_map)) + " "


def fascia_word(badge: str, name: str) -> str:
    """The fascia as it appears at the front of the prepared name ("bannerc", "bannere"), or ""."""
    key = " ".join(str(badge or "").upper().split())
    words = normalise(name)
    if key in FASCIA_WORDS and (words + " ").startswith(FASCIA_WORDS[key] + " "):
        return FASCIA_WORDS[key]
    return next((fascia for fascia in sorted(FASCIA_WORDS.values(), key=len, reverse=True)
                 if (words + " ").startswith(fascia + " ")), "")


def place_tokens(name: str, fascia: str) -> list[str]:
    words = normalise(name).split(" ")
    if fascia:
        lead = fascia.split(" ")
        if words[:len(lead)] == lead:
            words = words[len(lead):]
    seen: list[str] = []
    for word in words:
        if len(word) >= 3 and word.isalpha() and word not in PLACE_STOP and word not in seen:
            seen.append(word)
    return seen


def store_aliases(key: str, name: str, badge: str, word_map: Mapping[str, str] | None = None) -> list[dict]:
    """Alias rows for one store: its full name, fascia + each place word, and each place word on its own. Aliases are
    stored prepared (normalised and word-mapped) so front ends only compare prepared text with them. A name that is only
    a chain ("Bannerj") isn't an alias: it names no particular store, and as a full name it would beat every place word,
    so any message naming that chain would open that store (7 Nov 2026). Such a store opens by its code, from the
    picker or from a list."""
    full = prepared(name, word_map or {}).strip()
    fascia = fascia_word(badge, full)
    rows = [] if full in CHAIN_NAMES or full == fascia else [{"Alias": full, "StoreKey": key, "Kind": KIND_NAME}]
    places = place_tokens(full, fascia)
    if fascia:
        rows += [{"Alias": f"{fascia} {place}", "StoreKey": key, "Kind": KIND_FASCIA_PLACE} for place in places
                 if f"{fascia} {place}" != full]
    rows += [{"Alias": place, "StoreKey": key, "Kind": KIND_PLACE} for place in places if place != full]
    return rows


def alias_table(stores: Iterable[Mapping], word_map: Mapping[str, str] | None = None) -> list[dict]:
    """Alias rows for every store, sorted for stable output; the same alias for the same store appears once. A store's
    other names ("Aka": the KPI report's name where field system now uses another) get the same aliases as its name."""
    rows: dict[tuple[str, str], dict] = {}
    for store in stores:
        for name in [store["Store Name"], *store.get("Aka", [])]:
            for row in store_aliases(store["StoreKey"], name, store.get("Badge", ""), word_map):
                have = rows.get((row["Alias"], row["StoreKey"]))
                if have is None or row["Kind"] < have["Kind"]:
                    rows[(row["Alias"], row["StoreKey"])] = row
    return sorted(rows.values(), key=lambda r: (r["Kind"], r["Alias"], r["StoreKey"]))


def intent_table(rows: Iterable[Mapping], word_map: Mapping[str, str] | None = None) -> list[dict]:
    """Intent phrases with their prepared form (Match) and table order (Order breaks ties)."""
    out = []
    for order, row in enumerate(rows, start=1):
        match = prepared(row["Phrase"], word_map or {}).strip()
        if match:
            out.append({"Phrase": row["Phrase"], "Section": row["Section"], "Match": match, "Order": order})
    return out


@dataclass(frozen=True)
class Resolution:
    status: str                         # store | candidates | none | notyours | route | help | next | gaps | REP_SECTIONS
                                        # | otherchain (a chain not in that place: the asker's stores there to pick)
                                        # | nochain (a chain not in that place, and none of the asker's stores there)
                                        # | callstart | callopen | outcome | callend | nocall (calls: step 9)
    store: str = ""                     # store, callstart, callopen: the store; notyours: the store named, when it was
                                        # one store; outcome, callend: the call's store
    candidates: tuple[str, ...] = ()
    section: str = DEFAULT_SECTION
    text: str = ""
    matched: str = ""                   # the alias that matched (otherchain/nochain: the place word)
    day: str = ""                       # route only: the day word asked about ("tomorrow", "thursday"), if any
    chain: str = ""                     # otherchain/nochain: the chain named (a CHAINS word)
    line: int = 0                       # outcome, or none for a number outside the checklist: the number said
    outcome: str = ""                   # outcome, or none for a number outside the checklist: the outcome said
    agreed: str = ""                    # outcome Agreed: the day agreed (ISO)


@dataclass
class LookupTables:
    stores: Mapping[str, Mapping]                    # StoreKey -> {"Store Name", "SM", "KPI Rep", "Route Sort"}, and
                                                     # for calls "Checklist" (its call checklist's length) and
                                                     # "Visits" (its planned visit dates, ISO)
    aliases: list[Mapping]                           # Alias (prepared), StoreKey, Kind
    intents: list[Mapping]                           # Phrase, Section, Match (prepared), Order
    word_map: Mapping[str, str] = field(default_factory=dict)
    chains: Mapping[str, frozenset] = field(default_factory=dict)   # StoreKey -> its chains (from its full names)

    def __post_init__(self):
        if not self.chains:
            found: dict[str, set[str]] = {}
            for row in self.aliases:
                if int(row["Kind"]) == KIND_NAME:
                    found.setdefault(row["StoreKey"], set()).update(chains_in(f" {row['Alias']} "))
            self.chains = {key: frozenset(words) for key, words in found.items()}

    def chain_text(self, key: str) -> str:
        """A store's chains as the Office Script and the app read them: " bannerd bannero " (blank: "  ")."""
        return " " + " ".join(sorted(self.chains.get(key, ()))) + " "


def section_for(text: str, intents: list[Mapping]) -> tuple[str, str]:
    best = None
    for row in intents:
        match = row["Match"]
        if f" {match} " in text:
            rank = (-len(match.split(" ")), -len(match), int(row["Order"]))
            if best is None or rank < best[0]:
                best = (rank, row["Section"], match)
    return (best[1], best[2]) if best else (DEFAULT_SECTION, "")


def candidate_order(keys: Iterable[str], tables: LookupTables, viewer_sm: str = "") -> list[str]:
    def rank(key: str):
        store = tables.stores[key]
        own = 0 if viewer_sm and store.get("SM") == viewer_sm else 1
        return own, int(store.get("Route Sort") or 0), str(store.get("Store Name", "")), key
    return sorted(set(keys), key=rank)


def is_follow_up(prepared_text: str, matched: str, intents: Iterable[Mapping]) -> bool:
    """A question was found and every word is a question word (any intent phrase's) or a follow-up word."""
    allowed = FOLLOW_UP_WORDS | {word for row in intents for word in row["Match"].split(" ")}
    return bool(matched) and all(word in allowed for word in prepared_text.split())


def resolve(text: str, tables: LookupTables, viewer_sm: str = "", last_store: str = "",
            visible: frozenset | set | None = None, last_candidates: Iterable[str] = (),
            last_section: str = "", call_store: str = "", today: str = "") -> Resolution:
    """visible: the stores the asker may open (None: every store). The text is always matched against every store,
    exactly as it would be for anyone; only then is the lock applied. A store the asker can't open, named by its code
    or as the one best match, is "notyours" (no figures); a tie between several stores keeps only the asker's own,
    and if that leaves one store, it's the answer. So a rep who names another rep's store never gets one of their own
    instead.

    last_candidates and last_section: the list just shown (candidates or otherchain) and its question, so "2" or "the
    second one" picks from it. A chain named with a place where that chain has no store (the best match is the place
    word alone) is never answered with another chain's store: "otherchain" lists the asker's own stores in that place
    to pick from, even if there's only one, and "nochain" says the asker has none there (naming no other rep's store).

    call_store: the store of the call open in the conversation ("" when none; a store the asker can't open counts as
    none), and today (ISO, needed with a call open) the asker's date: step 9. A store question asked as "start call"
    that opens a store is "callstart", or "callopen" when it's call_store."""
    found = _resolve(text, tables, viewer_sm, last_store, visible, last_candidates, last_section, call_store, today)
    if found.status == "store" and found.section == CALL_START_SECTION:
        status = "callopen" if call_store and found.store == call_store else "callstart"
        return replace(found, status=status, section=CALL_SECTION)
    return found


def _resolve(text: str, tables: LookupTables, viewer_sm: str, last_store: str, visible: frozenset | set | None,
             last_candidates: Iterable[str], last_section: str, call_store: str, today: str) -> Resolution:
    def can_open(key: str) -> bool:
        return key in tables.stores and (visible is None or key in visible)

    if last_store and not can_open(last_store):
        last_store = ""
    if call_store and not can_open(call_store):
        call_store = ""
    prepared_text = prepared(text, tables.word_map)
    section, matched = section_for(prepared_text, tables.intents)
    store_section = (STORE_SECTION_FOR.get(section, DEFAULT_SECTION) if section in NO_STORE_SECTIONS else section)
    code = code_key(prepared_text)
    if code and code in tables.stores:
        status = "store" if can_open(code) else "notyours"
        return Resolution(status, code, (), store_section, prepared_text.strip(), code.lower())
    listed = [key for key in last_candidates if key]
    pick = pick_index(prepared_text, tables.intents, matched) if listed and not code else 0
    if 0 < pick <= len(listed) and listed[pick - 1] in tables.stores:
        key = listed[pick - 1]
        pick_section = store_section if matched else (last_section if last_section in PICK_SECTIONS else DEFAULT_SECTION)
        return Resolution("store" if can_open(key) else "notyours", key, (), pick_section, prepared_text.strip(), str(pick))
    if call_store:
        if not today:
            raise ValueError("resolve needs today (ISO) when a call is open")
        call = tables.stores[call_store]
        command = call_command(prepared_text, date.fromisoformat(today), call.get("Visits") or (), tables.word_map)
        if command is not None and command.kind == "callend":
            return Resolution("callend", call_store, (), CALL_SECTION, prepared_text.strip())
        if command is not None:
            if 1 <= command.line <= int(call.get("Checklist") or 0):
                return Resolution("outcome", call_store, (), CALL_SECTION, prepared_text.strip(), line=command.line,
                                  outcome=command.outcome, agreed=command.agreed)
            return Resolution("none", "", (), CALL_SECTION, prepared_text.strip(), line=command.line,
                              outcome=command.outcome)
    elif call_command(prepared_text, date.fromisoformat(today) if today else KIND_DAY, (), tables.word_map) is not None:
        return Resolution("nocall", "", (), CALL_SECTION, prepared_text.strip())
    best_rank, best_keys, best_alias = None, set(), ""
    for row in tables.aliases:
        alias = row["Alias"]
        if f" {alias} " not in prepared_text or row["StoreKey"] not in tables.stores:
            continue
        rank = (int(row["Kind"]), -len(alias.split(" ")), -len(alias))
        if best_rank is None or rank < best_rank:
            best_rank, best_keys, best_alias = rank, {row["StoreKey"]}, alias
        elif rank == best_rank:
            best_keys.add(row["StoreKey"])
    if not best_keys:
        follow_up = not code and is_follow_up(prepared_text, matched, tables.intents)
        if last_store in tables.stores and follow_up and section not in NO_STORE_SECTIONS:
            return Resolution("store", last_store, (), section, prepared_text.strip(), "")
        if section in NO_STORE_SECTIONS:
            status = NO_STORE_STATUS[section]
        elif follow_up and section in ROUTE_FALLBACK:
            status = ROUTE_FALLBACK[section]
        else:
            status = "none"
        return Resolution(status, section=section, text=prepared_text.strip(),
                          day=day_word(prepared_text) if status == "route" else "")
    named = chains_in(prepared_text)
    if named and best_rank[0] == KIND_PLACE:
        in_chain = {key for key in best_keys if tables.chains.get(key, frozenset()) & set(named)}
        if in_chain:
            best_keys = in_chain
        else:
            mine = [key for key in candidate_order(best_keys, tables, viewer_sm) if can_open(key)]
            return Resolution("otherchain" if mine else "nochain", "", tuple(mine[:MAX_CANDIDATES]), store_section,
                              prepared_text.strip(), best_alias, chain=named[0])
    if len(best_keys) == 1:
        key = next(iter(best_keys))
        status = "store" if can_open(key) else "notyours"
        return Resolution(status, key, (), store_section, prepared_text.strip(), best_alias)
    mine = [key for key in candidate_order(best_keys, tables, viewer_sm) if can_open(key)]
    if not mine:
        return Resolution("notyours", "", (), store_section, prepared_text.strip(), best_alias)
    if len(mine) == 1:
        return Resolution("store", mine[0], (), store_section, prepared_text.strip(), best_alias)
    return Resolution("candidates", "", tuple(mine[:MAX_CANDIDATES]), store_section, prepared_text.strip(), best_alias)


def day_word(prepared_text: str) -> str:
    """The first day word in the text ("" if none)."""
    return next((word for word in prepared_text.split() if word in DAY_WORDS), "")


def day_date(word: str, today: date) -> date:
    """The day a day word means: today, tomorrow, or the next such weekday on or after today."""
    if word in ("", "today"):
        return today
    if word == "tomorrow":
        return today + timedelta(days=1)
    return today + timedelta(days=(DAY_WORDS.index(word) - 2 - today.weekday()) % 7)


def _in_call_order(calls: Iterable[Mapping]) -> list[Mapping]:
    return sorted(calls, key=lambda call: (str(call["date"]), int(call["order"])))


def next_call(calls: Iterable[Mapping], last_store: str, today: str) -> tuple[Mapping, int, int] | None:
    """One SM's next call: the call after the open store on today's route, else today's first call, else the first
    call of the next day with calls. calls: route rows with key, date (ISO) and order. Returns (call, its number that
    day, calls that day), or None when nothing is planned after today in the brief."""
    rows = _in_call_order(calls)
    todays = [call for call in rows if call["date"] == today]
    keys = [call["key"] for call in todays]
    after = keys.index(last_store) + 1 if last_store in keys else 0
    if after < len(todays):
        return todays[after], after + 1, len(todays)
    later = [call for call in rows if call["date"] > today]
    if not later:
        return None
    day = [call for call in later if call["date"] == later[0]["date"]]
    return day[0], 1, len(day)


def gap_calls(calls: Iterable[Mapping], gaps: Mapping[str, int], today: str) -> list[Mapping]:
    """One rep's planned stores with KPI gaps that are still to visit (today on): each store once, at its next call, in
    call order."""
    seen: set[str] = set()
    out = []
    for call in _in_call_order(calls):
        if call["date"] >= today and int(gaps.get(call["key"], 0) or 0) > 0 and call["key"] not in seen:
            seen.add(call["key"])
            out.append(call)
    return out
