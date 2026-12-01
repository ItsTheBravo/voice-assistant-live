"""VoiceAI Live: the brain of the voice demo (live/server.py).

No AI writes any figure. Each question goes to the same lookup and replies as the Teams agent and the phone app
(tools/agent_replies.answer), and what is said aloud is the same facts read out (tools/spoken.py). This module adds
only what a spoken conversation needs around them:

- the conversation's memory, kept as the agent's topic kept it: the store last answered for, the list just shown and
  its question, and the open call (its store, when it started and the outcomes logged in it);
- tidying what speech recognition heard: a wake word or filler at the start ("hey VoiceAI", "um", "okay so") is
  dropped; and when nothing matches, a word one or two letters away from a known store, place or question word is
  corrected once (difflib ratio CORRECT_RATIO or more). The reply always names the store it opened, so a wrong
  correction is heard straight away;
- a few conversation words that never reach the lookup (thanks, stop, repeat that, goodbye), with fixed replies;
  a greeting ("good morning", "can you hear me?") answered with the day's calls; a nod ("grand", "sound", "got it")
  not answered at all;
- a few questions the agent has no phrase for, answered here from the same brief with fixed wording: who VoiceAI is
  and where its figures come from, the week's calls, what's still to log on the open call, and that promotions
  aren't in the figures. Anything else that matches nothing gets one fixed line saying what VoiceAI can answer;
- outcomes kept one per checklist line, as the VoiceAI Outcomes list keeps them: saying "1 fixed" twice counts once;
  and a turn that matched nothing (often misheard) doesn't wipe the list just offered, so "the first one" still works;
- the spoken version of each reply, follow-up suggestions and the call banner for the screen.

Set up for the demo on 9 Nov 2026 ("I need a working build like ChatGPT voice or
Gemini Live for the demo"). Calls and outcomes stay in this conversation's memory: nothing is written to the
VoiceAI lists.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_replies as replies  # noqa: E402
import podcast  # noqa: E402
import spoken  # noqa: E402
import store_lookup as lookup  # noqa: E402

BRIEF = ROOT / "data" / "brief.json"
TENANT = ROOT / "config" / "tenant.json"
DEFAULT_PERSONA = "Cara Quill"      # the demo's rep
CORRECT_RATIO = 0.8                     # how close a misheard word must be to a known word to be corrected
CORRECT_MIN_LENGTH = 6                  # shorter words are never corrected ("owner" isn't "tower")
# Said in conversation but not in the lookup's phrases (config/intents.csv). BEFORE_PHRASES are rewritten before the
# lookup ("next stop" would otherwise find a "Bus Stop" store); VOICE_PHRASES only when nothing else matched, so a
# call command such as "2 out of stock" is never rewritten. Voice only, for the 9 Nov 2026 demo; candidates for
# config/intents.csv.
def _calls_on(match: re.Match) -> str:
    """"my calls <day>" for a question about the day's plan, keeping a day word said ("tomorrow", "thursday")."""
    said = match.group(0).split()
    day = next((word for word in lookup.DAY_WORDS if word in said), "today")
    return f"my calls {day}"


OUTCOME_AHEAD = r"(?= (?:is |was )?(?:fixed|done|agreed|refused|not now|not today|out of stock|wholesaler))"
BEFORE_PHRASES = ((re.compile(r"\bnext (?:stop|shop|one up)\b"), "next store"),
                  (re.compile(r"\b(?:start(?:ing)? (?:my|this) (?:call|visit)|start(?:ing)? (?:the|a) visit)\b"),
                   "start call"),
                  (re.compile(r"^(?:i'?m |i am )?check(?:ing)? in(?: now| here)?$"), "start call"),
                  (re.compile(r"\bwhat (?:should|do|can|could) i (?:order|sell in|sell|push|get listed)\b"),
                   "what's missing"),
                  # misheard on recordings, 8 Nov 2026: "Start Cool", "To agreed for Friday"; 9 Nov: "End gone" (quiet),
                  # "Start callin'", "End calls", "End Corn", "End colon" (people talking nearby)
                  (re.compile(r"\b(start|end|begin|finish) (?:cool|col|colon|cole|coal|caul|core|corn|cold|kohl|gone"
                              r"|goal|gall|calls|callin'?|calling|caller)(?![\w'])"),
                   r"\1 call"),
                  # ... and said on its own, "start" or "end" and one short word beginning with a c or k sound is the
                  # call ("End coin", people talking nearby, 10 Nov 2026); longer, it may be a store ("start Bannerd
                  # Swords"), so it is left alone
                  (re.compile(r"^(start|end|begin|finish) [ck][a-z']{1,5}$"), r"\1 call"),
                  (re.compile(rf"^(?:number )?(?:to|too){OUTCOME_AHEAD}"), "2"),
                  (re.compile(rf"^(?:number )?for{OUTCOME_AHEAD}"), "4"),
                  (re.compile(rf"^(?:number )?won{OUTCOME_AHEAD}"), "1"),
                  # a chain said as a possessive ("I'm at Bannerd's in Swords", "Bannern's"): the chain (9 Nov 2026)
                  (re.compile(r"\b(" + "|".join(re.escape(chain) for chain in sorted(lookup.CHAIN_NAMES, key=len,
                                                                                       reverse=True)) + r")'s\b"),
                   r"\1"),
                  # heard with people talking nearby (9 Nov 2026): "Where am I on the lead table?"
                  (re.compile(r"\blead(?:er)? (?:table|board)\b"), "league table"))
VOICE_PHRASES = ((re.compile(r"\b(?:talk|chat) (?:to (?:the |them |him |her )?(?:owner|manager) )?about\b"),
                  "talking points"),
                 (re.compile(r"\bgetting on\b"), "doing"),
                 (re.compile(r"\bout of stock\b"), "missing"),
                 (re.compile(r"^(?:i'?m|i am|we'?re|that'?s (?:me|us)|all) (?:finished|done)(?: here| now)?$"),
                  "end call"),
                 (re.compile(r"^(?:i'?m|i am) (?:leaving|heading off|off)(?: now)?$"), "end call"),
                 (re.compile(r"^(?:let'?s )?(?:wrap(?:ping)? (?:it |this )?up|(?:i'?m )?check(?:ing)? out"
                             r"|finish(?:ing)? up|close (?:the |my |this )?call|end (?:the |my |this )?(?:call|visit)"
                             r"|call (?:done|over|complete)|(?:all )?done here)(?: now)?$"), "end call"),
                 (re.compile(r"^.*\b(?:my day|day look(?:s|ing)? like|plan for (?:today|tomorrow|the day)"
                             r"|how many (?:calls|stores|visits)|my (?:plan|schedule|route|diary|journey plan))\b.*$"),
                  _calls_on),
                 (re.compile(r"^.*\b(?:first (?:call|store|stop|visit)|where do i start"
                             r"|after (?:this|here|that)(?: one)?)\b.*$"), "next store"),
                 (re.compile(r"\b(?:not|isn'?t|aren'?t) (?:ranged|listed|stocked)\b|\branging\b|\bsell in\b"
                             r"|\bat stake\b|\bhow much money\b|\bmoney on the table\b"), "missing"),
                 (re.compile(r"\bhow(?:'s| is| are)? (?:the |this )?(?:store|shop|it|they) "
                             r"(?:doing|performing|going|getting on)\b"), "how am i doing here"),
                 (re.compile(r"\bwhen (?:was|were) (?:i|we) (?:last )?(?:here|in|at)\b"
                             r"|\bwhen did (?:i|we) (?:last )?(?:visit|call|come)(?: in| here| to)?\b"
                             r"|\blast time i was (?:here|in|at)\b"), "last visit"),
                 (re.compile(r"\bactivations?\b"), "priorities"),
                 (re.compile(r"^.*\b(?:my month|month going|my numbers|my figures|my performance|my scores?"
                             r"|my points|doing this month)\b.*$"), "my kpis"))
# Asked when nothing matched: answered here, from the brief, rather than rewritten for the lookup.
WEEK_RE = re.compile(r"\b(?:this|my|the|next) week\b|\bweek look(?:s|ing)? like\b")
PROMO_RE = re.compile(r"\b(?:promotions?|promos?|deals?|offers?|discounts?)\b")
LEFT_RE = re.compile(r"\b(?:what'?s left|what is left|what left|what else|anything else|anything left|what'?s remaining"
                     r"|what remains|still to (?:do|log)|left to (?:do|log)|have i (?:got )?left|checklist"
                     r"|where was i)\b")
PICK_RE = re.compile(r"^(?:the |number )?(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|one|two|three|four"
                     r"|five|\d+)(?: one)?$")
PODCAST_RE = re.compile(r"\bpod ?casts?\b|\bhal[ei]on ?a ?i daily\b|\b(?:daily|morning) (?:briefing|episode|show)\b"
                        r"|\btoday'?s (?:episode|show)\b")
STOREISH_RE = re.compile(r"\b(?:i'?m|i am|we'?re) (?:at|in)\b|\b(?:store|shop|branch|sto ?\d+)\b")
SPEECH_WORDS = 75                       # a reply said aloud stops after about this many words; the rest is on screen
CHECKLIST_SAID = 5                      # checklist lines said aloud at the start of a call
ON_SCREEN = "The rest is on screen."

# Said before the question, never part of it.
NAME = r"(?:hal[ei]on\s*(?:a\.?\s*i\.?|ai)?|ha[iy]ley\s*on(?:\s*ai)?)"
NAME_RE = re.compile(rf"\b{NAME}\b", re.IGNORECASE)
WAKE_RE = re.compile(rf"^\s*(?:(?:hey|hi|hello|ok|okay)[\s,]+)?{NAME}\b[\s,.!?:;-]*", re.IGNORECASE)
FILLER_RE = re.compile(r"^\s*(?:(?:um+|uh+|erm+|er|ah+|so|okay|ok|right|well|hey|hi|hello|yeah|yes"
                       r"|good (?:morning|afternoon|evening)|morning|afternoon)\b[\s,.!?:;-]*)+", re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s']")
TWICE_RE = re.compile(r"\b(\w+(?:\s+\w+){0,3})(?:[,.]?\s+\1\b)+", re.IGNORECASE)

GREETINGS = frozenset({"hello", "hi", "hey", "hiya", "howya", "hello there", "hi there", "hey there", "good morning",
                       "morning", "good afternoon", "afternoon", "good evening", "evening", "how are you",
                       "how are you doing", "how are ya", "how's it going", "hows it going", "how are things",
                       "how are you getting on", "how's things", "hows things", "what's up", "whats up",
                       "what's the story", "whats the story",
                       "what's the craic", "whats the craic", "are you there", "you there", "can you hear me"})
HEARD_ME = frozenset({"are you there", "you there", "can you hear me"})
THANKS = frozenset({"thanks", "thank you", "thanks a million", "cheers", "thank you very much", "great thanks",
                    "perfect thanks", "brilliant thanks", "lovely thanks", "thanks very much", "nice one",
                    "perfect", "brilliant", "great", "lovely", "thanks a lot", "thank you so much", "many thanks",
                    "grand thanks", "sound thanks", "class thanks", "cool thanks", "nice thanks", "cheers thanks",
                    "great stuff thanks", "ta"})
ACK = frozenset({"grand", "sound", "great stuff", "class", "deadly", "nice", "cool", "got it", "gotcha", "fair enough",
                 "no problem", "lovely stuff", "super", "excellent", "amazing", "good stuff", "very good", "good",
                 "fine", "interesting", "wow", "that's great", "thats great", "okay cool", "ok cool", "grand job",
                 "brilliant stuff", "great job", "good job", "nice job", "right so", "grand so", "all good",
                 "no worries", "understood", "noted", "makes sense", "fantastic", "awesome", "magic", "no", "nope",
                 "nah", "no thanks", "no thank you", "i'm good", "im good", "that's grand", "thats grand"})
STOP = frozenset({"stop", "cancel", "never mind", "nevermind", "be quiet", "quiet", "shush", "that's enough",
                  "thats enough", "stop talking", "hold on", "wait", "shut up", "enough", "please stop",
                  "stop please", "stop it", "hush", "pause", "hang on", "one second", "one sec", "hold on a second",
                  "hold on a sec", "stop stop", "stop the podcast", "stop podcast", "pause the podcast",
                  "pause podcast", "stop playing", "stop the episode"})
REPEAT = frozenset({"repeat", "repeat that", "say that again", "come again", "sorry what", "what did you say",
                    "pardon", "again", "sorry", "say again", "one more time", "what was that", "what's that",
                    "whats that", "say it again", "repeat please", "can you repeat that", "could you repeat that",
                    "sorry say again", "sorry what was that", "pardon me"})
BYE = frozenset({"bye", "goodbye", "good bye", "that's all", "thats all", "that's it", "thats it", "see you",
                 "see ya", "bye bye", "talk soon", "that's everything", "thats everything"})
META_REPLIES = {"thanks": "You're welcome.", "bye": "Talk soon.", "stop": "", "repeat": ""}
ABOUT = frozenset({"who are you", "what are you", "what's your name", "whats your name", "what is your name",
                   "who am i talking to", "who's this", "whos this", "who is this", "introduce yourself",
                   "tell me about yourself", "what is this", "what's this", "whats this", "what do you do",
                   "who made you", "who built you", "how do you work", "how does this work", "are you ai",
                   "are you an ai", "is this ai", "are you chatgpt", "are you a robot", "are you copilot"})
DATA_ASKED = frozenset({"where does the data come from", "where do your figures come from",
                        "where do you get your figures", "where do the numbers come from",
                        "where do the figures come from", "where's the data from", "wheres the data from",
                        "where is the data from", "where do you get your data", "where do you get the data",
                        "where does this come from", "where do you get your information", "how up to date is this",
                        "how old is this data", "how old is the data", "how current is this",
                        "how current is the data", "when was this updated", "when was the data updated",
                        "is this live", "is this live data", "is the data live", "how fresh is the data"})
ABOUT_SPEECH = ("I'm VoiceAI, your store brief. Ask about your calls, any of your stores, their gaps, core range and "
                "the tills, your KPIs or the league table. Every figure comes straight from this week's brief, by the "
                "same rules as the VoiceAI agent and app. No AI writes the numbers.")
PROMO_SPEECH = ("Promotions aren't in VoiceAI's figures yet. For a store I can give you the gaps, core range, Product A "
                "at the tills, KPIs, priorities and the last visit.")
OFF_TOPIC = "That's not one I can answer. I can tell you about your calls, any of your stores, and how you're doing."
# "Start call" with no store in the conversation: the agent can't match it to a store, and two words that match
# nothing would otherwise get no answer at all (found 9 Nov 2026).
CALL_START_RE = re.compile(r"^(?:start|begin|starting) (?:the |my |a |this )?(?:call|visit)$")
NEEDS_STORE = "Which store are you at? Say the store first, then \"start call\"."

# Follow-up suggestions on screen.
STORE_CHIPS = ("Gaps", "KPIs", "LastVisit", "Call", "Priorities")
REP_CHIPS = (("My calls today", "my calls today"), ("Next store", "next store"), ("My KPIs", "how am I doing"),
             ("League table", "league table"), ("Today's podcast", "play my podcast"))


@dataclass
class Session:
    """One conversation: who is signed in, and what the agent's topic would remember between messages."""
    login: str
    today: str = ""                       # ISO; blank: the laptop's date
    last_store: str = ""
    last_candidates: str = ""
    last_section: str = ""
    call_store: str = ""
    call_started: datetime | None = None
    call_log: str = ""
    call_outcomes: dict = field(default_factory=dict)   # checklist line -> its latest outcome, as call_log entries
    last_speech: str = ""
    turns: int = 0


def clean(heard: str) -> str:
    """What was heard, without a wake word or fillers at the start, a phrase said twice in a row ("End call, end
    call": Whisper sometimes repeats itself), or spaces and full stops at the ends."""
    text = str(heard or "").strip()
    for _ in range(3):
        before = text
        text = WAKE_RE.sub("", text)
        text = FILLER_RE.sub("", text)
        if text == before:
            break
    text = TWICE_RE.sub(r"\1", text)
    return text.strip(" \t\r\n.,;:!?-")


def plain(text: str) -> str:
    """Lower case, punctuation off, single spaces (for the conversation words)."""
    return " ".join(PUNCT_RE.sub(" ", str(text).lower().replace("’", "'")).split())


def edit_distance(a: str, b: str) -> int:
    """Letters to add, drop or change to turn a into b (Levenshtein)."""
    row = list(range(len(b) + 1))
    for i, letter in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (letter != other))
    return row[-1]


def meta_kind(text: str) -> str:
    """"thanks", "stop", "repeat", "bye", "ack" (a nod: "grand", "got it") or "" for a question."""
    said = plain(text)
    for kind, phrases in (("thanks", THANKS), ("stop", STOP), ("repeat", REPEAT), ("bye", BYE), ("ack", ACK)):
        if said in phrases:
            return kind
    return ""


def greeting_of(heard: str) -> str | None:
    """The greeting said ("good morning", "can you hear me"); "" for VoiceAI's name alone ("Hey VoiceAI"); None
    for anything else."""
    raw = str(heard or "")
    said = plain(NAME_RE.sub(" ", raw))
    found = phrase_in(said, GREETINGS)
    if found:
        return found
    if NAME_RE.search(raw) and said in ("", "ok", "okay", "right", "so", "yes", "yeah"):
        return ""
    return None


YOU_RE = re.compile(r"\b(?:yous|youse|ye|ya)\b")


def phrase_in(said: str, phrases: frozenset) -> str:
    """The phrase said, from phrases: "yous", "ye" or "ya" taken as "you" ("who are yous?"), and a phrase of 10 letters
    or more matched one letter out; "" when none is."""
    said = YOU_RE.sub("you", said)
    if said in phrases:
        return said
    if len(said) >= 10:
        for phrase in sorted(phrases):
            if len(phrase) >= 10 and abs(len(phrase) - len(said)) <= 1 and edit_distance(said, phrase) <= 1:
                return phrase
    return ""


def minutes_since(started: datetime | None, now: datetime) -> str:
    """Whole minutes since the call started, half a minute rounding up, as the agent's flow works them out."""
    if started is None:
        return ""
    return str(int((now - started).total_seconds() + 30) // 60)


def sentences(text: str) -> list[str]:
    """Speech split for streaming: at full stops, question and exclamation marks; a piece under 4 words joins the next
    one (so "Bannerc Ardee." isn't said alone), and one over 28 words splits at its middle comma."""
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if part.strip()]
    joined: list[str] = []
    carry = ""
    for part in parts:
        part = f"{carry} {part}".strip() if carry else part
        carry = ""
        if len(part.split()) < 4:
            carry = part
            continue
        joined.append(part)
    if carry:
        if joined:
            joined[-1] = f"{joined[-1]} {carry}"
        else:
            joined.append(carry)
    out: list[str] = []
    for part in joined:
        if len(part.split()) > 28 and "," in part:
            commas = [match.start() for match in re.finditer(",", part)]
            middle = min(commas, key=lambda at: abs(at - len(part) / 2))
            out.extend([part[:middle + 1].strip(), part[middle + 1:].strip()])
        else:
            out.append(part)
    return out


def capped(text: str, words: int = SPEECH_WORDS) -> str:
    """The first sentences of text up to about `words` words, then ON_SCREEN when some were left out."""
    said, count = [], 0
    for piece in (piece for piece in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if piece):
        size = len(piece.split())
        if said and count + size > words:
            return " ".join([*said, ON_SCREEN])
        said.append(piece)
        count += size
    return " ".join(said)


def join(*parts: str) -> str:
    """Sentences joined, each ending in a full stop."""
    out = []
    for part in parts:
        part = str(part or "").strip().rstrip(",;:").strip()
        if part:
            out.append(part if part[-1] in ".?!" else part + ".")
    return " ".join(out)


COUNT_RE = re.compile(r"\b(fixed|agreed|refused|wholesaler out of stock|not now) (\d+)\b", re.IGNORECASE)


def drop_zero_counts(text: str) -> str:
    """A call's summary said with only the outcomes logged: "Fixed 1, agreed 0, refused 0, ..." -> "Fixed 1"; with
    every count zero, "Nothing logged on this call"."""
    head, _, rest = text.partition(". ")
    if not COUNT_RE.search(rest):
        return text
    kept = [part.strip() for part in re.split(r",\s*(?=(?:fixed|agreed|refused|wholesaler|not now)\b)", rest,
                                                flags=re.IGNORECASE)
            if not re.match(r"(?:fixed|agreed|refused|wholesaler out of stock|not now) 0\b", part.strip(),
                            re.IGNORECASE)]
    body = ", ".join(part.rstrip(".") for part in kept if part.rstrip("."))
    if not body:
        return join(head, "Nothing logged on this call")
    return join(head, body[0].upper() + body[1:])


class Brain:
    """This week's brief, answered the agent's way, for spoken conversations."""

    def __init__(self, brief_path: Path = BRIEF, tenant_path: Path = TENANT):
        self.brief = json.loads(Path(brief_path).read_text(encoding="utf-8"))
        tenant = json.loads(Path(tenant_path).read_text(encoding="utf-8")) if Path(tenant_path).exists() else {}
        self.access = replies.access_map(tenant)
        self.data = replies.agent_data(self.brief, self.access)
        self.stores = {store["key"]: store for store in self.brief["stores"]}
        self.reps = {sm["sm"]: sm for sm in self.brief["sms"]}
        self.vocabulary_list: list[str] = []
        self.vocabulary = self._vocabulary()
        self.place_words = self._place_words()
        self.owner = next((login for login, role in sorted(self.access.items()) if role == "owner"), "")
        self.outcomes = podcast.load_outcomes()

    # ---- who is talking ---------------------------------------------------------------------------------------------
    def personas(self) -> list[dict]:
        """The reps (by name, with their login and team) and, last, the owner's own sign-in (every store)."""
        out = [{"name": sm["sm"], "login": sm.get("login") or "", "team": sm.get("team") or "",
                "planned": bool(sm.get("planned"))} for sm in self.brief["sms"] if sm.get("login")]
        out.sort(key=lambda person: person["name"])
        if self.owner:
            out.append({"name": "Me (every store)", "login": self.owner, "team": "Owner", "planned": False})
        return out

    def login_for(self, persona: str) -> str:
        """A persona's login, by name or login; the demo's rep when not found."""
        wanted = str(persona or "").strip().lower()
        for person in self.personas():
            if wanted in (person["name"].lower(), person["login"].lower()):
                return person["login"]
        return self.reps[DEFAULT_PERSONA]["login"] if DEFAULT_PERSONA in self.reps else self.owner

    def new_session(self, persona: str = DEFAULT_PERSONA, today: str = "") -> Session:
        return Session(login=self.login_for(persona), today=today)

    def rep_of(self, session: Session) -> dict | None:
        return self.reps.get(self.data.logins.get(session.login.lower(), ""))

    def stores_of(self, session: Session) -> list[dict]:
        rep = self.rep_of(session)
        if rep is None:
            return list(self.stores.values())
        return [store for store in self.stores.values() if rep["sm"] in (store["sm"], store.get("kpi_rep"))]

    def prompt_for(self, session: Session) -> str:
        """Words the speech recogniser should expect: VoiceAI, the chains, this rep's places (the next planned calls'
        first), products and the call commands."""
        places: list[str] = []
        not_places = {word.lower() for word in lookup.PLACE_STOP} | {"express", "corporate", "group"}
        stores = sorted(self.stores_of(session), key=lambda store: (not store.get("next_visit"),
                                                                    str(store.get("next_visit") or ""),
                                                                    str(store.get("route_sort") or "")))
        for store in stores:
            for word in re.findall(r"[A-Z][a-z']{3,}", store["name"]):
                if word not in places and word.lower() not in lookup.CHAIN_NAMES and word.lower() not in not_places:
                    places.append(word)
        chains = ", ".join(sorted(set(lookup.CHAIN_NAMES.values())))
        # Names only: with the call commands listed too, Whisper sometimes went on copying them ("Start call" heard
        # as "Start call, end call, end call", 8 Nov 2026); plain words it hears well without help.
        return f"VoiceAI. {chains}. {', '.join(places[:45])}. Product A, Product C, Product B, Product E."

    # ---- one turn ---------------------------------------------------------------------------------------------------
    def today_of(self, session: Session, now: datetime) -> str:
        return session.today or now.date().isoformat()

    def _answer(self, session: Session, text: str, today: str, now: datetime) -> dict:
        on_call = bool(session.call_store)
        return replies.answer(self.data, text, session.login, session.last_store, today, session.last_candidates,
                              session.last_section, session.call_store if on_call else "",
                              session.call_log if on_call else "",
                              minutes_since(session.call_started, now) if on_call else "")

    def correct(self, text: str) -> str:
        """The prepared text with each unknown word of CORRECT_MIN_LENGTH letters or more replaced by the closest known
        word with the same first letter, one letter away (two for words of 9 letters or more); "" when nothing
        changed. "swards" -> "swords", "hollywell" -> "holywell"; "blahtown" isn't "ashtown"."""
        words = lookup.prepared(text, self.data.tables.word_map).split()
        changed = False
        for at, word in enumerate(words):
            if len(word) < CORRECT_MIN_LENGTH or word in self.vocabulary or not word.isalpha():
                continue
            allowed = 2 if len(word) >= 9 else 1
            close = [known for known in difflib.get_close_matches(word, self.vocabulary_list, n=5, cutoff=CORRECT_RATIO)
                     if known[0] == word[0] and edit_distance(word, known) <= allowed]
            if close:
                words[at], changed = close[0], True
        return " ".join(words) if changed else ""

    @staticmethod
    def rephrase(text: str) -> str:
        """VOICE_PHRASES applied (lower case); "" when none applies."""
        said = plain(text)
        out = said
        for pattern, phrase in VOICE_PHRASES:
            out = pattern.sub(phrase, out)
        return out if out != said else ""

    def near_meta(self, said: str) -> str:
        """A conversation word slightly misheard ("Grand." heard as "Grandi", "thanx"): one or two words, none a word
        VoiceAI knows (so "Rush" is never "hush"), one letter from a conversation phrase of 4 letters or more; that
        phrase's kind, else ""."""
        words = said.split()
        if not 1 <= len(words) <= 2 or any(word in self.vocabulary for word in words):
            return ""
        for kind, phrases in (("ack", ACK), ("thanks", THANKS), ("stop", STOP), ("bye", BYE)):
            if any(len(phrase) >= 4 and edit_distance(said, phrase) <= 1 for phrase in phrases):
                return kind
        return ""

    def chain_fix(self, said: str) -> str:
        """said (lower case) with each word of 5 letters or more that VoiceAI doesn't know replaced by the chain it is
        one letter from (two for 7 letters or more), same first letter: a chain name heard with a letter wrong (heard on a
        recording, 8 Nov 2026). Chains are few and unlike each other, so this is safe before the lookup; "" when nothing
        changed."""
        words = said.split()
        chains = [chain for chain in lookup.CHAIN_NAMES if " " not in chain and len(chain) >= 4]
        changed = False
        for at, word in enumerate(words):
            if len(word) < 5 or not word.isalpha() or word in self.vocabulary or word in chains:
                continue
            allowed = 2 if len(word) >= 7 else 1
            close = [chain for chain in chains if chain[0] == word[0] and edit_distance(word, chain) <= allowed]
            if len(close) == 1:
                words[at], changed = close[0], True
        return " ".join(words) if changed else ""

    def known_words(self, text: str) -> str:
        """The prepared text with the words VoiceAI doesn't know left out ("give me some talking points" -> "give me
        talking points"), each known one corrected as correct() does; "" when nothing was left out. Numbers stay."""
        words = (self.correct(text) or lookup.prepared(text, self.data.tables.word_map)).split()
        kept = [word for word in words if word in self.vocabulary or word in lookup.FOLLOW_UP_WORDS
                or not word.isalpha() or word in lookup.PICK_WORDS]
        return " ".join(kept) if kept and len(kept) < len(words) else ""

    def ask(self, session: Session, heard: str, now: datetime | None = None) -> dict:
        """One turn: what was heard -> the reply (as written), what to say, suggestions and the call banner."""
        now = now or datetime.now()
        today = self.today_of(session, now)
        greeting = greeting_of(heard)
        if greeting is not None:
            return self.greet(session, str(heard or "").strip(" \t\r\n.,;:!?-"), greeting, today, now)
        text = clean(heard)
        if not text:
            return {"kind": "ignore", "heard": heard}
        kind = meta_kind(text) or self.near_meta(plain(text))
        if kind == "ack":
            return {"kind": "ignore", "heard": text}
        if kind:
            speech = session.last_speech if kind == "repeat" else META_REPLIES[kind]
            return {"kind": "meta", "meta": kind, "heard": text, "speech": speech, "sentences": sentences(speech),
                    "chips": self.chips({"status": "help"}, session), "call": self.call_banner(session)}
        said = plain(text)
        if phrase_in(said, ABOUT):
            return self.own(session, text, "help", f"**VoiceAI**\n\n{ABOUT_SPEECH}", ABOUT_SPEECH, today)
        if phrase_in(said, DATA_ASKED):
            return self.data_source(session, text, today)
        if PODCAST_RE.search(said) or PODCAST_RE.search(plain(heard)):
            return self.podcast(session, text, said, today)
        if session.call_store and LEFT_RE.search(said):
            return self.call_left(session, text, today)
        asked = said
        for pattern, phrase in BEFORE_PHRASES:
            asked = pattern.sub(phrase, asked)
        asked = self.chain_fix(asked) or asked
        asked = asked if asked != said else text
        corrected = asked if asked != text else ""
        result = self._answer(session, asked, today, now)
        if result["status"] == "none" and not result.get("outcome"):
            if WEEK_RE.search(said):
                return self.week(session, text, said, today)
            if PROMO_RE.search(said):
                return self.own(session, text, "none", PROMO_SPEECH, PROMO_SPEECH, today)
            rephrased = self.rephrase(asked)
            for fixed in (rephrased, self.correct(rephrased or asked), self.known_words(rephrased or asked)):
                if not fixed:
                    continue
                retry = self._answer(session, fixed, today, now)
                if retry["status"] != "none":
                    result, corrected = retry, fixed
                    break
        speech = None
        if result["status"] == "none" and not result.get("outcome"):
            if CALL_START_RE.match(asked if asked != text else said):
                return self.own(session, text, "none", NEEDS_STORE, NEEDS_STORE, today)
            if len(said.split()) <= 2 and not self.storeish(said) and not PICK_RE.match(said):
                return {"kind": "ignore", "heard": text}   # a word or two that match nothing: a nod or noise, misheard
            speech = self.none_speech(said, result, session)
            if speech != self.generic(result["reply"]):
                result = {**result, "reply": speech}
        return self.finish(session, text, corrected, result, today, now, speech)

    def finish(self, session: Session, text: str, corrected: str, result: dict, today: str, now: datetime,
               speech: str | None = None) -> dict:
        """The turn as sent to the screen, after the conversation's memory is updated."""
        self.remember(session, result, now)
        speech = self.speech(result, session) if speech is None else speech
        session.last_speech = speech
        session.turns += 1
        return {"kind": "answer", "heard": text, "corrected": corrected, "status": result["status"],
                "store": result["store"], "storeName": result.get("storeName", ""), "section": result["section"],
                "reply": result["reply"], "speech": speech, "sentences": sentences(speech),
                "chips": self.chips(result, session), "call": self.call_banner(session),
                "cards": self.cards(result), "outcome": result.get("outcome", ""),
                "agreedBy": result.get("agreedBy", ""), "today": today}

    def own(self, session: Session, text: str, status: str, reply: str, speech: str, today: str,
            chips: list[tuple[str, str]] | None = None, store: str = "") -> dict:
        """A turn answered here rather than by the agent's lookup (fixed wording, figures from the brief)."""
        session.last_speech = speech
        session.turns += 1
        shown = [{"label": label, "ask": ask} for label, ask in chips] if chips else self.chips({"status": status},
                                                                                              session)
        return {"kind": "answer", "heard": text, "corrected": "", "status": status, "store": store,
                "storeName": self.stores.get(store, {}).get("name", ""), "section": "", "reply": reply,
                "speech": speech, "sentences": sentences(speech), "chips": shown, "call": self.call_banner(session),
                "cards": None, "outcome": "", "agreedBy": "", "today": today}

    # ---- answered here, from the brief -------------------------------------------------------------------------------
    def calls_on(self, rep: dict, day: str) -> list[dict]:
        return sorted((call for call in self.brief["route"] if call["sm"] == rep["sm"] and call["date"] == day),
                      key=lambda call: int(call["order"]))

    def greet(self, session: Session, text: str, greeting: str, today: str, now: datetime) -> dict:
        """Hello back, by first name, with the day's calls on screen and the count and first call said."""
        rep = self.rep_of(session)
        if greeting in HEARD_ME:
            hello = "Yes, I'm here"
        else:
            hello = next((word.capitalize() for word in ("morning", "afternoon", "evening") if word in greeting), "Hi")
        if rep is None:
            speech = join(hello, "Ask me about any store, or say help")
            return self.own(session, text, "help", speech, speech, today)
        lead = f"{hello}, {rep['sm'].split()[0]}"
        calls = self.calls_on(rep, today)
        if calls:
            first = self.stores.get(calls[0]["key"], {}).get("name", calls[0]["key"])
            count = f"{len(calls)} call{'' if len(calls) == 1 else 's'}"
            speech = join(lead, f"You've {count} today, starting at {spoken.speakable(first)}")
        else:
            later = sorted({call["date"] for call in self.brief["route"] if call["sm"] == rep["sm"]
                            and call["date"] > today})
            if later:
                calls = self.calls_on(rep, later[0])
                first = self.stores.get(calls[0]["key"], {}).get("name", calls[0]["key"])
                speech = join(lead, "No calls planned today",
                              f"Next, {spoken.day_words(later[0])}: {len(calls)} call{'' if len(calls) == 1 else 's'},"
                              f" starting at {spoken.speakable(first)}")
            else:
                speech = join(lead, "No calls planned today")
        result = self._answer(session, "my calls today", today, now)
        return self.finish(session, text, "", result, today, now, speech)

    def podcast(self, session: Session, text: str, said: str, today: str) -> dict:
        """VoiceAI Daily (tools/podcast.py) for the signed-in rep, for today or the day said ("tomorrow's podcast"),
        each sentence in its host's voice. The transcript goes on screen."""
        rep = self.rep_of(session)
        if rep is None:
            speech = "VoiceAI Daily is made for each rep. Sign in as a rep to hear theirs."
            return self.own(session, text, "help", speech, speech, today)
        word = next((word for word in said.replace("'s", " ").split() if word in lookup.DAY_WORDS), "")
        day = lookup.day_date(word, date.fromisoformat(today)).isoformat()
        episode = podcast.daily(self.brief, rep["sm"], day, self.outcomes)
        parts, voices, hosts = [], [], []
        for line in episode.lines:
            for piece in sentences(line.text):
                parts.append(piece)
                voices.append(podcast.HOST_VOICES[line.host])
                hosts.append(line.host)
        speech = " ".join(parts)
        session.last_speech = speech
        session.turns += 1
        again = f"play {word}'s podcast" if word and word != "today" else "play my podcast"
        chips = [{"label": "My calls today", "ask": "my calls today"}, {"label": "Next store", "ask": "next store"},
                 {"label": "Play it again", "ask": again}]
        return {"kind": "answer", "heard": text, "corrected": "", "status": "podcast", "store": "", "storeName": "",
                "section": "", "reply": episode.transcript(), "speech": speech, "sentences": parts, "voices": voices,
                "hosts": hosts, "chips": chips, "call": self.call_banner(session), "cards": None, "outcome": "",
                "agreedBy": "", "today": today}

    def data_source(self, session: Session, text: str, today: str) -> dict:
        """Where the figures come from: the brief's own source summary and data note."""
        build = self.brief["build"]
        note = str(build.get("Data Note") or "")
        said = re.sub(r"\s*\(([^)]*)\)", r", \1", note).replace(" · ", "; ")
        speech = join("It all comes from this week's VoiceAI brief: static files, not live BI",
                      spoken.speakable(said[:1].upper() + said[1:]))
        reply = "\n\n".join(part for part in ("**Where the figures come from**", build.get("Source Summary") or "",
                                              f"_{note}_" if note else "") if part)
        return self.own(session, text, "help", reply, speech, today)

    def week(self, session: Session, text: str, said: str, today: str) -> dict:
        """The calls planned per day this week (from today) or next week, from the journey plan in the brief."""
        rep = self.rep_of(session)
        if rep is None:
            return self.own(session, text, "none", OFF_TOPIC, OFF_TOPIC, today)
        start = date.fromisoformat(today)
        if "next week" in said:
            start += timedelta(days=7 - start.weekday())
            label = "Next week"
        else:
            label = "This week" if start.weekday() == 0 else "The rest of this week"
        end = start + timedelta(days=6 - start.weekday())
        counts = Counter(call["date"] for call in self.brief["route"] if call["sm"] == rep["sm"]
                         and start.isoformat() <= call["date"] <= end.isoformat())
        days = sorted(counts)
        if days:
            total = sum(counts.values())
            speech = join(f"{label}: {total} calls over {len(days)} day{'' if len(days) == 1 else 's'}",
                          ", ".join(f"{date.fromisoformat(day):%A} {counts[day]}" for day in days))
            lines = "\n".join(f"- {replies.day_label(day)}: {counts[day]} call{'' if counts[day] == 1 else 's'}"
                              for day in days)
            reply = f"**{label}: {total} calls**\n\n{lines}"
        else:
            speech = join(f"{label}: no calls planned")
            reply = f"**{label}**\n\nNo calls planned."
        return self.own(session, text, "week", reply, speech, today,
                        chips=[("My calls today", "my calls today"), ("Next store", "next store"),
                               ("My KPIs", "how am I doing")])

    def call_left(self, session: Session, text: str, today: str) -> dict:
        """The open call's checklist lines with no outcome logged yet."""
        store = self.stores.get(session.call_store, {})
        name = store.get("name", session.call_store)
        left = [item for item in store.get("checklist") or [] if item["text"] not in session.call_outcomes]
        if left:
            items = [f"{item['number']}, {spoken.lower_first(spoken.speakable(item.get('shown') or item['text']))}"
                     for item in left[:CHECKLIST_SAID]]
            more = [f"and {len(left) - len(items)} more on screen"] if len(left) > len(items) else []
            speech = join(f"Still to log at {spoken.speakable(name)}: {items[0]}", *items[1:], *more,
                          "Say the number and the outcome")
            reply = "\n\n".join([f"**Still to log at {name}**",
                                 "\n".join(f"{item['number']}. {item.get('shown') or item['text']}" for item in left)])
            number = left[0]["number"]
            chips = [(f"{number} fixed", f"{number} fixed"), (f"{number} agreed Friday", f"{number} agreed friday"),
                     ("End call", "end call")]
        else:
            speech = join("Everything on this call's checklist is logged", 'Say "end call" when you leave')
            reply = "Everything on this call's checklist is logged. Say **end call** when you leave."
            chips = [("End call", "end call")]
        return self.own(session, text, "left", reply, speech, today, chips=chips, store=session.call_store)

    @staticmethod
    def storeish(said: str) -> bool:
        """The words name a chain or say where the rep is ("I'm at ..."): a store was asked for."""
        return bool(STOREISH_RE.search(said) or set(said.split()) & set(lookup.CHAIN_NAMES) or "bannere" in said)

    def none_speech(self, said: str, result: dict, session: Session) -> str:
        """What to say when nothing matched: the list again for a pick that isn't on it; the agent's reply when a
        store was asked for; otherwise what VoiceAI can answer."""
        if PICK_RE.match(said):
            keys = [key for key in session.last_candidates.split("|") if key in self.stores]
            if not keys:
                return "There's no list to pick from. Say the store name and town."
            names = [spoken.speakable(self.stores[key]["name"]) for key in keys]
            if len(names) == 1:
                return join(f"There's just one: {names[0]}", 'Say "the first one"')
            return join(f"There are {len(names)} on the list",
                        *(f"{number}, {name}" for number, name in enumerate(names, 1)), "Say the number")
        if self.storeish(said):
            return self.generic(result["reply"])
        return OFF_TOPIC

    @staticmethod
    def remember(session: Session, result: dict, now: datetime) -> None:
        """What the agent's topic kept between messages (agent_kit/topic_fallback.yaml up to 8 Nov 2026). Two voice
        changes: a turn that matched nothing keeps it all (it was often misheard), and outcomes are kept one per
        checklist line, the latest winning, as the VoiceAI Outcomes list keeps them."""
        status = result["status"]
        if status == "none":
            return
        if result["store"] and status != "notyours":
            session.last_store = result["store"]
        session.last_candidates = result["candidates"]
        session.last_section = result["section"]
        if status == "callstart":
            session.call_store, session.call_started, session.call_log = result["store"], now, ""
            session.call_outcomes = {}
        elif status == "outcome":
            agreed = f":{result['agreedBy']}" if result.get("agreedBy") else ""
            line = result.get("lineText") or f"line {len(session.call_outcomes) + 1}"
            session.call_outcomes[line] = f"{result['outcome']}{agreed}"
            session.call_log = "".join(f"|{entry}" for entry in session.call_outcomes.values())
        elif status == "callend":
            session.call_store, session.call_started, session.call_log = "", None, ""
            session.call_outcomes = {}

    # ---- what is said -----------------------------------------------------------------------------------------------
    def speech(self, result: dict, session: Session) -> str:
        """The reply as said aloud: the same facts, from the brief (spoken.py) where the reply is a store, a rep answer
        or the calls; otherwise the written reply read out, its footnote left off, at most about SPEECH_WORDS words."""
        status, reply = result["status"], result["reply"]
        store = self.stores.get(result["store"])
        rep = self.rep_of(session)
        if status == "store" and store:
            return spoken.section_text(store, result["section"]) or self.generic(reply)
        if status == "next" and store:
            note = re.search(r"Next call: [^\n]+", reply)
            return join(spoken.speakable(note.group(0)) if note else "", spoken.brief_text(store))
        if status in lookup.REP_SECTIONS and rep is not None:
            return capped(spoken.rep_text(rep, status))
        if status == "route" and rep is not None:
            label = re.search(r"^(\w{3} \d{1,2} \w{3}): \d+ calls? planned", reply, re.MULTILINE)
            day = next((day for owner, day in sorted(self.data.routes) if owner == rep["sm"] and label
                        and replies.day_label(day) == label.group(1)), "")
            calls = [call for call in self.brief["route"] if call["sm"] == rep["sm"] and call["date"] == day]
            if calls:
                return capped(spoken.route_text(calls, self.stores, day))
        if status in ("candidates", "otherchain"):
            head = reply.split("\n\n")[:2]
            keys = [key for key in result["candidates"].split("|") if key in self.stores]
            names = [f"{number}, {spoken.speakable(self.stores[key]['name'])}" for number, key in enumerate(keys, 1)]
            return join(*(spoken.speakable(part) for part in head), *names, "Say the number")
        if status in ("callstart", "callopen") and store:
            lead = "Call started" if status == "callstart" else spoken.speakable(reply.split("\n\n")[0])
            sheet = spoken.section_text(store, "call") if status == "callstart" else ""
            checklist = store.get("checklist") or []
            items = [f"{item['number']}, {spoken.lower_first(spoken.speakable(item.get('shown') or item['text']))}"
                     for item in checklist[:CHECKLIST_SAID]]
            said = [f"Your checklist: {items[0]}", *items[1:]] if items else ["Nothing to log on this call"]
            if len(checklist) > len(items):
                said.append(f"and {len(checklist) - len(items)} more on screen")
            tip = 'Say the number and the outcome, like "1 fixed"' if items else 'Say "end call" when you leave'
            return join(lead, sheet, *said, tip)
        if status == "callend":
            return drop_zero_counts(self.generic(reply, words=200))
        if status == "help" and rep is not None:
            store = next((self.stores[call["key"]]["name"] for call in self.calls_on(rep, session.today or
                                                                                 date.today().isoformat())
                          if call["key"] in self.stores), "")
            example = f'"I\'m at {spoken.speakable(store)}, what do I need to know?" ' if store else ""
            return join(f"Say a store and what you need, like {example}".strip(),
                        'Then "what\'s missing?", "last visit?" or "start call". For yourself: "my calls today", '
                        '"how am I doing?" or "league table". Every answer comes straight from this week\'s brief')
        if status == "outcome":
            logged = re.match(r"Logged: (\d+)\. (.+?) → (.+)$", reply.split("\n\n")[0].strip())
            if logged:
                number, line, outcome = logged.groups()
                said = spoken.speakable(outcome)
                return join(f"Logged. Number {number}, {spoken.lower_first(spoken.speakable(line))}: "
                            f"{said[:1].lower() + said[1:]}")
        return self.generic(reply)

    @staticmethod
    def generic(reply: str, words: int = SPEECH_WORDS) -> str:
        """The written reply read out: footnotes (a paragraph in _italics_) left off, the arrow said as a colon, "e.g."
        as "for example", and the hint to use a store code (STO…) left out: it can't be said."""
        paragraphs = [part.strip() for part in str(reply).split("\n\n") if part.strip()]
        kept = [part for part in paragraphs if not (part.startswith("_") and part.endswith("_"))]
        text = "\n".join(kept).replace("→", ":").replace("e.g.", "for example")
        text = re.sub(r",? or the store code \(STO…\)", "", text)
        text = re.sub(r",? or the store code and your question, for example \"[^\"]*\"", "", text)
        text = re.sub(r",?\s*\"(?:STO|NEW)\d+[^\"]*\"", "", text)
        return capped(spoken.speakable(text), words)

    # ---- the screen -------------------------------------------------------------------------------------------------
    def chips(self, result: dict, session: Session) -> list[dict]:
        """Follow-ups to tap; each asks what a rep could say."""
        status = result.get("status", "")
        on_call = bool(session.call_store)
        chips: list[tuple[str, str]] = []
        if status in ("store", "next", "callopen", "outcome") and (status != "outcome" or on_call):
            chips.append(("End call", "end call") if on_call else ("Start call", "start call"))
            shown = result.get("section", "")
            for section in STORE_CHIPS:
                if section != shown and not (on_call and section == "Call"):
                    chips.append((lookup.REPLY_TITLES[section], lookup.ASK_PHRASES[section]))
        elif status == "callstart":
            store = self.stores.get(result.get("store", ""), {})
            if store.get("checklist"):
                chips += [("1 fixed", "1 fixed"), ("1 agreed Friday", "1 agreed friday")]
                if len(store["checklist"]) > 1:
                    chips.append(("2 fixed", "2 fixed"))
            chips.append(("End call", "end call"))
        elif status == "callend":
            chips += [("Next store", "next store"), ("My calls today", "my calls today")]
        elif status in ("candidates", "otherchain"):
            keys = [key for key in result.get("candidates", "").split("|") if key in self.stores]
            chips += [(f"{number}. {self.stores[key]['name']}", str(number)) for number, key in enumerate(keys, 1)]
        else:
            chips += list(REP_CHIPS)
        seen, out = set(), []
        for label, ask in chips:
            if ask not in seen:
                seen.add(ask)
                out.append({"label": label, "ask": ask})
        return out[:6]

    def call_banner(self, session: Session) -> dict | None:
        if not session.call_store:
            return None
        store = self.stores.get(session.call_store, {})
        return {"store": session.call_store, "name": store.get("name", session.call_store),
                "started": session.call_started.isoformat(timespec="seconds") if session.call_started else "",
                "outcomes": len([entry for entry in session.call_log.split("|") if entry])}

    def cards(self, result: dict) -> dict | None:
        """The tiles behind a store reply (the store's header and the tiles shown), for the screen."""
        store = self.stores.get(result.get("store", ""))
        if store is None or result["status"] not in ("store", "next", "callstart", "callopen"):
            return None
        calling = result["status"] in ("callstart", "callopen")
        section = "Call" if calling else (result.get("section") or lookup.DEFAULT_SECTION)
        tiles = sorted(store["tiles"], key=lambda tile: tile["order"])
        if section != lookup.DEFAULT_SECTION:
            tiles = [tile for tile in tiles if tile["section"] == section]
        return {"key": store["key"], "name": store["name"], "sm": store["sm"], "visit": store.get("visit_note", ""),
                "range": store.get("range_note", ""), "section": section,
                "checklist": [{"number": item["number"], "text": item.get("shown") or item["text"]}
                              for item in store.get("checklist") or []] if calling else [],
                "tiles": [{"section": tile["section"], "title": tile["title"], "headline": tile["headline"],
                           "caption": tile["caption"], "severity": tile["severity"],
                           "lines": [{"text": line["text"], "severity": line["severity"]} for line in tile["lines"]]}
                          for tile in tiles]}

    # ---- words the recogniser may get slightly wrong -----------------------------------------------------------------
    def _vocabulary(self) -> set[str]:
        tables = self.data.tables
        words: set[str] = set()
        for row in tables.aliases:
            words.update(str(row["Alias"]).split())
        for row in tables.intents:
            words.update(str(row["Match"]).split())
        for before, after in (tables.word_map or {}).items():
            words.update(str(before).split())
            words.update(str(after).split())
        for chain in lookup.CHAIN_NAMES:
            words.update(chain.split())
        words.update(lookup.OUTCOME_WORDS)
        words.update(("start", "end", "call", "next", "store", "calls", "today", "tomorrow"))
        found = {word for word in words if word.isalpha() and len(word) >= 3}
        self.vocabulary_list = sorted(found)
        return found

    def _place_words(self) -> set[str]:
        """Words that name a store, a place or a chain (the stores' names and aliases, the chains), less every word the
        questions and commands use: a transcript with one of these names somewhere."""
        tables = self.data.tables
        names: set[str] = set()
        for row in tables.aliases:
            names.update(str(row["Alias"]).lower().split())
        for chain in lookup.CHAIN_NAMES:
            names.update(chain.split())
        common: set[str] = set(lookup.FOLLOW_UP_WORDS) | set(lookup.OUTCOME_WORDS) | set(lookup.DAY_WORDS)
        for row in tables.intents:
            common.update(str(row["Match"]).lower().split())
        common.update(("start", "end", "call", "calls", "next", "store", "stores", "today", "my", "the", "a", "an",
                       "in", "on", "at", "for", "and", "one", "two", "three", "four", "five", "number", "first",
                       "second", "third", "last", "new", "how", "doing", "missing", "podcast"))
        return {word for word in names - common if word.isalpha() and len(word) >= 3}

    def names_a_place(self, heard: str) -> bool:
        """Whether what was heard names a store, a place or a chain, or gives a store code."""
        words = lookup.prepared(clean(heard), self.data.tables.word_map).split()
        return any(word in self.place_words or re.fullmatch(r"(?:sto|new)\d+", word) for word in words)

    def quick_ok(self, session: Session, heard: str, now: datetime | None = None) -> bool:
        """Whether a quick transcript (the small, fast recogniser's) can be answered without waiting for the full one:
        it names no store, place or chain (the full recogniser, told the rep's places, hears names better) and gives a
        sure answer, not "couldn't match" and not ignored. Tried on a copy of the conversation: nothing changes."""
        if not str(heard or "").strip() or self.names_a_place(heard):
            return False
        trial = replace(session, call_outcomes=dict(session.call_outcomes))
        turn = self.ask(trial, heard, now)
        return turn["kind"] in ("answer", "meta") and turn.get("status") != "none"


def demo_date(text: str) -> str:
    """A date given for rehearsal (YYYY-MM-DD), or ""."""
    try:
        return date.fromisoformat(str(text)).isoformat()
    except ValueError:
        return ""
