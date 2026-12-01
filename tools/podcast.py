"""VoiceAI Daily: a rep's podcast episode, written by fixed rules from this week's brief.

Step 4 of the VoiceAI plan (requirements agreed 7 Nov 2026). This is the sample the product owner asked for on 8 Nov
2026 ("Both": a sample podcast for the demo, the agent and app afterwards). Two hosts take turns, Alex Brook and Sam
Ridge (the names agreed on 7 Nov 2026). A daily episode is about two minutes (MAX_WORDS):

1. the welcome: the day, how many calls, where the route starts and finishes;
2. the route: the day's calls grouped by their top issue (the brief's top_issue, the first "Before you go in" line),
   the biggest group first; a group of up to NAMED stores is named, a bigger one counted;
3. the calls with most at stake (up to DIVES; fewer if the episode would run over MAX_WORDS): most euros a month at
   stake in distribution gaps first (the Gaps tile), then most to fix, then route order. For each, its "Before you go
   in" lines and its till sales against last year. Up by GOOD_NEWS % or more is said as "good news": the one
   rule-based reaction agreed, which may only be used when growth is positive;
4. the actions agreed at earlier visits that are due at today's calls (the call sheet's "Agreed on ..." lines), or
   that none are;
5. the last working day's wins: lines the rep logged Fixed (the outcome log, data/OutcomeLog.csv), when there are any;
6. the rep's place in their team's league table for the month, and who leads (the league table is shared);
7. the sign-off.

A rep with no dated plan (Multiples) hears their STORES stores with most to fix instead of the route; a planned rep with
no calls that day hears when the next ones are.

No AI writes it: every figure, date, store, product and name is the brief's or the outcome log's, in fixed sentences.
(The plan was an AI-written script checked against the brief; that needs the Copilot Credits the environment hasn't
got, so it is fixed rules, the agreed fallback.)

    py tools\\podcast.py --rep "Cara Quill" --day 2026-11-09      # print the episode
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import spoken  # noqa: E402
from spoken import (DAY_NAMES, _ENTRY_RE, _join, _listed, _ordinal, _tile, _unbold, day_words,  # noqa: E402
                    lower_first, speakable)

ROOT = TOOLS.parent
BRIEF = ROOT / "data" / "brief.json"
OUTCOME_LOG = ROOT / "data" / "OutcomeLog.csv"

HOSTS = {"Alex": "Alex Brook", "Sam": "Sam Ridge"}    # agreed 7 Nov 2026 (the Product B and Product A puns)
# Phonon's British voices (no open voice is Irish): the product owner chose Maeve on 10 Nov 2026; Hugh, the other host in the
# samples he heard, is Sam. Kokoro's bf_emma and bm_george until then (8 Nov 2026).
HOST_VOICES = {"Alex": "phonon:Maeve", "Sam": "phonon:Hugh"}
FIRST_HOST = "Alex"
TITLE = "VoiceAI Daily"
# Hand-overs (agreed 10 Nov 2026): a host ends their turn with a question the other host's next line answers, at the
# start of each part of the episode, so the two talk to each other rather than take turns reading. Fixed wording, no
# figures and no names but the hosts', the rep's and the last working day's; one of each part's versions a day, in
# turn ({other} is the host who answers).
HANDOVERS = {
    "route": ("What's the first thing to fix, {other}?", "So, {other}, what's on the route?",
              "Where do we start, {other}?"),
    "stake": ("So, {other}, where's the most at stake?", "Which one has the most at stake, {other}?",
              "And where's the most at stake?"),
    "fix": ("So, {other}, where's the most to fix?", "Which one has the most to fix, {other}?",
            "And where's the most to fix?"),
    "next": ("And after that?", "What's next, {other}?", "Where else, {other}?"),
    "agreed": ("Anything agreed for today, {other}?", "Any agreed actions due?", "What was agreed for today, {other}?"),
    "wins": ("And {previous}'s wins, {other}?", "Any wins from {previous}?"),
    "league": ("And the league table, {other}?", "Where's {rep} on the league table?",
               "How about the league table, {other}?"),
}
MAX_WORDS = 340        # about two minutes at spoken.WORDS_PER_MINUTE (the daily length agreed: about 2 minutes)
DIVES = 3              # the calls with most at stake, said in more depth (2 to 3 agreed)
BEFORE_LINES = 3       # "Before you go in" lines said for each of them
NAMED = 3              # a route group of up to this many stores is named; a bigger one is counted
GROUPS = 4             # route groups said; any others are "in the app"
STORES = 5             # a rep with no dated plan: their stores with most to fix (agreed for Multiples)
AGREED_SAID = 3
WINS_SAID = 3
GOOD_NEWS = 5.0        # till sales up this % or more is said as "good news" (build, 8 Nov 2026: "+0.4%" sounded odd)
STAKE_RE = re.compile(r"€([\d,]+) a month at stake")
GROWTH_RE = re.compile(r"([+\u2212-])(\d+(?:\.\d+)?)% on ([A-Z][a-z]+ \d{4})")


@dataclass
class Line:
    host: str           # a key of HOSTS
    text: str           # as it is said (spoken.speakable wording; the voice's normaliser does the rest)


@dataclass
class Episode:
    rep: str
    day: str            # ISO
    lines: list[Line] = field(default_factory=list)
    stores: list[str] = field(default_factory=list)     # the store keys it talks about, in the order it does

    @property
    def title(self) -> str:
        return f"{TITLE}: {day_words(self.day)}"

    def words(self) -> int:
        return sum(spoken.word_count(line.text) for line in self.lines)

    def transcript(self) -> str:
        """Markdown: the title in bold, then each line as "**Alex:** ..."."""
        return "\n\n".join([f"**{self.title}**", *(f"**{line.host}:** {line.text}" for line in self.lines)])

    def say(self, text: str, host: str | None = None) -> None:
        """A line for the given host, or the other host from the last line; a host's two lines in a row are one."""
        text = _join(text)
        if not text:
            return
        if host is None:
            host = FIRST_HOST if not self.lines else next(h for h in HOSTS if h != self.lines[-1].host)
        if self.lines and self.lines[-1].host == host:
            self.lines[-1].text = f"{self.lines[-1].text} {text}"
        else:
            self.lines.append(Line(host, text))

    def hand_over(self, part: str, nth: int = 0, **names: str) -> None:
        """The host who spoke last ends their turn with the day's question for this part (HANDOVERS; the nth time in
        an episode, the next version on); the other host's next line answers it."""
        if not self.lines:
            return
        versions = HANDOVERS[part]
        pick = (date.fromisoformat(self.day).toordinal() + list(HANDOVERS).index(part) + nth) % len(versions)
        other = next(h for h in HOSTS if h != self.lines[-1].host)
        self.lines[-1].text = f"{self.lines[-1].text} {versions[pick].format(other=other, **names)}"


# ---- figures from the brief ------------------------------------------------------------------------------------------
def at_stake(store: dict) -> int | None:
    """Euros a month at stake in distribution gaps (the Gaps tile's caption: "€87 a month at stake · September 2026")."""
    tile = _tile(store, "Gaps")
    found = STAKE_RE.search(tile["caption"]) if tile else None
    return int(found.group(1).replace(",", "")) if found else None


def growth(store: dict) -> tuple[float, str, str] | None:
    """Till sales against last year (the Sales tile's caption: "October till sales · +17.3% on October 2025"):
    (17.3, "17.3%", "October 2025"); None when the store has no till sales."""
    tile = _tile(store, "Sales")
    found = GROWTH_RE.search(tile["caption"]) if tile else None
    if not found:
        return None
    sign, value, month = found.groups()
    return float(value) * (1 if sign == "+" else -1), f"{value}%", month


def before_lines(store: dict, limit: int = BEFORE_LINES) -> list[str]:
    tile = _tile(store, "Before")
    return [speakable(line["text"]) for line in (tile or {"lines": []})["lines"]][:limit]


def agreed_due(store: dict) -> list[str]:
    """The call sheet's lines for actions agreed at earlier visits and due by this one ("Agreed on ..., for ...")."""
    tile = _tile(store, "Call")
    return [speakable(line["text"]) for line in (tile or {"lines": []})["lines"]
            if str(line.get("rule") or "").startswith("agreed:")]


def to_fix(store: dict) -> int:
    return int(store.get("problems") or 0)


def most_at_stake(stores: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """(position, store) with something to fix, most at stake first: euros a month at stake in distribution gaps, then
    most to fix, then position."""
    worth = [item for item in stores if at_stake(item[1]) or to_fix(item[1])]
    return sorted(worth, key=lambda item: (-(at_stake(item[1]) or 0), -to_fix(item[1]), item[0]))


def last_working_day(day: str) -> str:
    """The working day before day: Friday for a Saturday, Sunday or Monday."""
    on = date.fromisoformat(day)
    back = {0: 3, 6: 2, 5: 1}.get(on.weekday(), 1)
    return (on - timedelta(days=back)).isoformat()


def load_outcomes(path: Path | str = OUTCOME_LOG) -> list[dict]:
    """The outcome log as exported by deploy_app.py export-logs ([] if there isn't one)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def wins(login: str, day: str, outcomes: list[dict] | None) -> list[tuple[str, str]]:
    """(store name, line) the rep logged Fixed at visits on the last working day before day, in the log's order."""
    previous = last_working_day(day)
    login = str(login or "").strip().lower()
    return [(row.get("Store Name") or row.get("StoreKey") or "", row.get("Line Text") or "")
            for row in outcomes or []
            if row.get("Outcome") == "Fixed" and str(row.get("Login") or "").strip().lower() == login
            and str(row.get("Visit Date") or "")[:10] == previous]


def league(rep: dict) -> str:
    """The rep's place in their team's league table for the month, and who leads: "On the Convenience league table for
    October 2026, you're fourth, with 100 points; Eli Rowe leads, with 180." "" when the table has no line for the
    team."""
    team = str(rep.get("team") or "")
    lines = (rep.get("sections") or {}).get("Leaderboard") or []
    line = next((line for line in lines if line.get("rule") == "month"
                 and _unbold(line["text"]).startswith(f"{team},")), None)
    if line is None:
        return ""
    head, colon, body = _unbold(line["text"]).partition(": ")
    month = head.partition(", ")[2]
    if not colon or not month:
        return ""
    entries = []
    for part in (part.strip() for part in body.split("·")):
        found = _ENTRY_RE.fullmatch(part)
        if found:
            entries.append((int(found.group(1)), found.group(2).strip(), found.group(3)))
    where = f"On the {team} league table for {month}"
    mine = [entry for entry in entries if entry[1] == rep["sm"]]
    if not mine:
        if f"{rep['sm']} not ranked" in body:
            return f"{where}, you're not ranked this month."
        return ""
    position, _, points = mine[0]
    joint = "joint " if sum(1 for entry in entries if entry[0] == position) > 1 else ""
    if position == 1:
        return f"{where}, you're {joint}top, with {points} points."
    leaders = [entry for entry in entries if entry[0] == 1]
    if not leaders:
        return f"{where}, you're {joint}{_ordinal(position)}, with {points} points."
    names = _listed([speakable(name) for _, name, _ in leaders])
    leads = "lead" if len(leaders) > 1 else "leads"
    return f"{where}, you're {joint}{_ordinal(position)}, with {points} points; {names} {leads}, with {leaders[0][2]}."


# ---- the episode -----------------------------------------------------------------------------------------------------
def route_beats(calls: list[dict], stores: dict[str, dict]) -> list[str]:
    """The day's calls grouped by their top issue, the biggest group first (then the first in route order)."""
    groups: dict[str, list[str]] = {}
    for call in calls:
        store = stores[call["key"]]
        issue = store.get("top_issue") if store.get("top_issue_severity") == 2 else ""
        groups.setdefault(issue or "", []).append(speakable(store["name"]))
    ordered = sorted(groups.items(), key=lambda item: -len(item[1]))
    beats = []
    for at, (issue, names) in enumerate(ordered[:GROUPS]):
        if len(names) == len(calls) and len(calls) > NAMED:
            who = "all of them"
        elif len(names) <= NAMED:
            who = _listed(names)
        else:
            who = f"{len(names)} of them" if at == 0 else f"{len(names)} more"
        if issue:
            thing = lower_first(speakable(issue))
            beats.append(f"At {who}, the first thing to fix is: {thing}" if at == 0 else f"At {who}, it's: {thing}")
        else:
            beats.append(f"At {who}, nothing's flagged to fix")
    rest = sum(len(names) for _, names in ordered[GROUPS:])
    if rest:
        beats.append(f"The other {rest} are in the app")
    return beats


def dive_beats(position: int | None, store: dict, first: bool, before: int) -> list[str]:
    """One call said in more depth: what's at stake, its "Before you go in" lines, its till sales against last year."""
    name = speakable(store["name"])
    where = f", your {_ordinal(position)} call" if position else ""
    today = " today" if position else ""
    stake = at_stake(store)
    if stake:
        lead = (f"The most at stake{today} is {name}{where}: €{stake:,} a month in distribution gaps" if first
                else f"Then {name}{where}: €{stake:,} a month at stake")
    else:
        things = f"{to_fix(store)} thing{'' if to_fix(store) == 1 else 's'} to fix"
        lead = f"The most to fix{today} is at {name}{where}: {things}" if first else f"Then {name}{where}: {things}"
    lines = before_lines(store, before)
    beats = [lead, _join(f"Before you go in: {lower_first(lines[0])}", *lines[1:]) if lines else ""]
    sales = growth(store)
    if sales and sales[0] >= GOOD_NEWS:
        beats.append(f"Good news there: till sales are up {sales[1]} on {sales[2]}")
    elif sales and sales[0] > 0:
        beats.append(f"Till sales there are up {sales[1]} on {sales[2]}")
    elif sales and sales[0] < 0:
        beats.append(f"Till sales there are down {sales[1]} on {sales[2]}")
    return [beat for beat in beats if beat]


def _episode(brief: dict, rep: dict, day: str, outcomes: list[dict] | None, dives: int, before: int) -> Episode:
    stores = {store["key"]: store for store in brief["stores"]}
    name = rep["sm"]
    first_name = name.split()[0]
    episode = Episode(rep=name, day=day)
    episode.say(f"Good morning, {first_name}. This is {TITLE} for {day_words(day)}. I'm {HOSTS['Alex']}")
    calls = sorted((call for call in brief["route"] if call["sm"] == name and call["date"] == day
                    and call["key"] in stores), key=lambda call: int(call["order"]))
    day_name = DAY_NAMES[date.fromisoformat(day).weekday()]
    if rep.get("planned") and calls:
        names = [speakable(stores[call["key"]]["name"]) for call in calls]
        if len(calls) == 1:
            episode.say(f"And I'm {HOSTS['Sam']}. You've one call today, at {names[0]}")
        else:
            episode.say(f"And I'm {HOSTS['Sam']}. You've {len(calls)} calls today, starting at {names[0]} and "
                        f"finishing at {names[-1]}")
        episode.stores += [call["key"] for call in calls]
        episode.hand_over("route")
        for beat in route_beats(calls, stores):
            episode.say(beat)
        chosen = most_at_stake([(int(call["order"]), stores[call["key"]]) for call in calls])[:dives]
    elif rep.get("planned"):
        later = sorted({call["date"] for call in brief["route"] if call["sm"] == name and call["date"] > day})
        if later:
            next_calls = sorted((call for call in brief["route"] if call["sm"] == name and call["date"] == later[0]
                                 and call["key"] in stores), key=lambda call: int(call["order"]))
            count = f"{len(next_calls)} call{'' if len(next_calls) == 1 else 's'}"
            episode.say(f"And I'm {HOSTS['Sam']}. No calls are planned today. Your next calls are on "
                        f"{day_words(later[0])}: {count}, starting at {speakable(stores[next_calls[0]['key']]['name'])}")
        else:
            episode.say(f"And I'm {HOSTS['Sam']}. No calls are planned today")
        chosen = []
    else:
        own = [store for store in brief["stores"] if name in (store["sm"], store.get("kpi_rep"))]
        top = most_at_stake([(0, store) for store in own])[:STORES]
        episode.say(f"And I'm {HOSTS['Sam']}. You've no dated calls, so here are your {len(top)} stores with most "
                    f"to fix")
        if top:
            episode.say(f"They're {_listed([speakable(store['name']) for _, store in top])}")
        episode.stores += [store["key"] for _, store in top]
        chosen = [(None, store) for _, store in top[:dives]]
    for at, (position, store) in enumerate(chosen):
        episode.hand_over(("stake" if at_stake(store) else "fix") if at == 0 else "next", nth=at)
        for beat in dive_beats(position, store, at == 0, before):
            episode.say(beat)
        if store["key"] not in episode.stores:
            episode.stores.append(store["key"])
    if rep.get("planned") and calls:
        due = [(speakable(stores[call["key"]]["name"]), line) for call in calls for line in agreed_due(stores[call["key"]])]
        episode.hand_over("agreed")
        if due:
            items = [f"At {where}: {lower_first(line)}" for where, line in due[:AGREED_SAID]]
            more = [f"And {len(due) - AGREED_SAID} more in the app"] if len(due) > AGREED_SAID else []
            verb = "is" if len(due) == 1 else "are"
            episode.say(_join(f"{len(due)} agreed action{'' if len(due) == 1 else 's'} {verb} due today", *items, *more))
        else:
            episode.say("Nothing agreed at earlier visits is due today")
    won = wins(rep.get("login") or "", day, outcomes)
    if won:
        previous = DAY_NAMES[date.fromisoformat(last_working_day(day)).weekday()]
        items = [f"Fixed at {speakable(where)}: {lower_first(speakable(line))}" for where, line in won[:WINS_SAID]]
        more = [f"And {len(won) - WINS_SAID} more"] if len(won) > WINS_SAID else []
        episode.hand_over("wins", previous=previous)
        episode.say(_join(f"{previous}'s wins: you fixed {len(won)} thing{'' if len(won) == 1 else 's'}", *items, *more))
    standing = league(rep)
    if standing:
        episode.hand_over("league", rep=first_name)
        episode.say(standing)
    episode.say(f"That's your {day_name}. Ask VoiceAI about any store as you go")
    episode.say(f"Good luck today, {first_name}")
    return episode


def daily(brief: dict, rep_name: str, day: str, outcomes: list[dict] | None = None) -> Episode:
    """The rep's daily episode for day (ISO), at most MAX_WORDS where it can be: fewer calls in depth first, then
    fewer of their lines."""
    rep = next((sm for sm in brief["sms"] if sm["sm"] == rep_name), None)
    if rep is None:
        raise ValueError(f"no rep called {rep_name!r} in the brief")
    episode = None
    for dives, before in [(dives, BEFORE_LINES) for dives in range(DIVES, -1, -1)] + [(1, 2), (1, 1), (0, 1)]:
        episode = _episode(brief, rep, day, outcomes, dives, before)
        if episode.words() <= MAX_WORDS:
            break
    return episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a rep's VoiceAI Daily episode")
    parser.add_argument("--rep", required=True)
    parser.add_argument("--day", default=date.today().isoformat())
    args = parser.parse_args(argv)
    brief = json.loads(BRIEF.read_text(encoding="utf-8"))
    episode = daily(brief, args.rep, args.day, load_outcomes())
    print(episode.transcript())
    minutes = episode.words() / spoken.WORDS_PER_MINUTE
    print(f"\n{episode.words()} words, about {minutes:.1f} minutes at {spoken.WORDS_PER_MINUTE} words a minute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
