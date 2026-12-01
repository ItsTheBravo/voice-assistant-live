"""Build the ClientAI app's weekly files: data/app/*.json, which the app loads through the flow ClientAIFile.

    py tools\\build_app_data.py

Locked access (decided 6 Nov 2026): no file a rep can load holds another rep's figures.

- open-<login> for each rep: the lookup tables and rules (every store's name and owner, so a store is matched exactly
  as it is for anyone, and another rep's store reads as "not yours"), and the rep's own part: their stores (the ones
  they own on the journey plan or in the KPI report) with summaries, tiles and loggable lines (each with its number on
  the call's checklist), their calls, their own answers (KPIs, till gaps, core range gaps) and the team's league table.
  Calls (step 2, part D): each store summary has its checklist's length and planned visit dates, and the rules have the
  call commands' words (rules.call), so "start call", "2 agreed Friday" and "end call" answer as in Teams.
- open-<login> for each owner and manager (config/tenant.json access.owners and access.managers): the same tables, every
  store's summary and every call, every rep's answers; tiles come per rep (tiles-<rep>) the first time one of their
  stores is opened. Owners also get View as and the self-test; managers (7 Nov 2026: a colleague) don't.
- tiles-<rep>: one rep's stores' tiles (owners only).
- tests: the self-test cases (owners only): the golden phrases (with the rep a case is locked to), next-call,
  calls-with-gaps and day cases.

ClientAIFile returns a rep only their own open-<login> file, whatever name is asked for; owners may have any file
(tools/deploy_app.py file-flow). A new week needs no Studio re-import or republish: rebuild the extract, run this, and
OneDrive syncs the files in place. Short keys keep the files small; KEYS documents them.

Spoken replies (step 3, 8 Nov 2026): the clips are data/audio/audio-<who>-<what>.mp3, listed in data/audio/manifest.json
(built by the spoken-reply build, not here). <who> is a rep's login as in open-<login> (who_of); <what> is
<storekey>-<section> (lower case), rep-<answer> or route-<yyyymmdd>. ClientAIFile gives a rep only clips under their own
<who>. The files say which clips exist without listing them: each store summary's "au" has a letter (rules.audio) for
each section with a clip under the reader's <who> (in an owner's or manager's file, the store's rep's), and me.audio has
each rep's answer and calls clips. No manifest, or one built before this brief, means no clips: the app then offers no
Listen. Run this again after the clips are built.
"""
from __future__ import annotations

import csv
import html
import json
import re
from datetime import date, datetime
from pathlib import Path

import agent_replies as replies
import rep_brief_logic as logic
import store_lookup as lookup

ROOT = Path(__file__).resolve().parents[1]
BRIEF = ROOT / "data" / "brief.json"
GOLDEN = ROOT / "agent_kit" / "golden_phrases.csv"
TENANT = ROOT / "config" / "tenant.json"
OUT = ROOT / "data" / "app"
AUDIO = ROOT / "data" / "audio"   # the spoken replies: <clip>.mp3 and manifest.json (the spoken-reply build writes them)
VERSION = 1
NOT_IN_A_NAME, MAX_NAME = (".", "/", "\\", ":", "%"), 64   # names ClientAIFile refuses (tools/deploy_app.py)
# A spoken reply's name: audio-<who>-<what>, which ClientAIFile reads from data/audio (up to MAX_CLIP_NAME characters;
# the longest in the 6 Nov 2026 build has 52).
CLIP_PREFIX, MAX_CLIP_NAME = "audio-", 80
# Each store reply's section as a clip name spells it (lower case), with the one-letter code a store's "au" lists.
AUDIO_SECTIONS = {section: (section.lower(), chr(ord("a") + number)) for number, section in enumerate(lookup.REPLY_TITLES)}
REP_CLIP, ROUTE_CLIP = "rep-", "route-"   # rep-scorecard (a rep's own answers, lookup.REP_SECTIONS), route-20261109
KEYS = {  # short key -> meaning, for whoever reads the files or the app's formulas
    "a": "alias (prepared)", "k": "store code", "n": "name, or alias kind", "m": "intent match (prepared)", "s": "section",
    "o": "order", "h": "heard / headline", "w": "word", "t": "text / title", "v": "severity",
    "r": "rule: its kind, then ':' and its item where it has one ('gap:Banneri MSL/60000000206623'); compare the kind",
    "c": "caption", "d": "date (ISO)", "sm": "the store's rep (journey plan, else KPI report)", "kr": "KPI report rep",
    "rs": "route sort", "nv": "next visit", "lb": "picker label", "vn": "visit note", "ti": "top issue",
    "tv": "top issue severity",
    "g": "KPI gaps", "gn": "gap note", "ab": "the store's about line (rep, visits, range)", "l": "lines",
    "nh": "name, HTML-escaped", "pl": "has a dated journey plan", "lt": "locked to (self-test: the rep a case runs as)",
    "owners": "|login|login| of the owners (config/tenant.json access.owners): every store, the View as picker",
    "managers": "|login|login| of the managers (config/tenant.json access.managers): every store, no View as or self-test",
    "me": "the signed-in user's own part: sm (blank for an owner or manager), stores, tiles, log, route, answers",
    "ch": "a store's chains, ' bannerd bannero ' (every chain word in its full names)",
    "lc": "the list just shown (self-test: store codes separated by |)", "lsc": "the list's question (self-test)",
    "cn": "a loggable line's number on the store's call checklist (brief.json checklist; 0: not on it)",
    "cc": "the number of lines on the store's call checklist", "vd": "the store's planned visit dates (ISO, | between)",
    "cs": "the store of the call open (self-test)", "cg": "the open call's log, |Fixed|Agreed:2026-11-13 (self-test)",
    "cm": "the open call's minutes (self-test)", "el": "expected checklist line (self-test, outcome)",
    "eo": "expected outcome (self-test)", "ea": "expected agreed day, ISO (self-test)",
    "au": "a store's spoken replies: the letter (rules.audio) of each section with a clip under the reader's <who> (an "
          "owner's or manager's file: the store's rep's); '' for none",
    "audio": "me.audio: each rep's <who> and their answer and calls clips (a rep's file: their own; owners: every rep); "
             "rules.audio: the store sections' clip words and letters",
    "who": "a rep's <who>: their login, lower case, with @ and . as hyphens (as in open-<login> and the clip names)",
    "rc": "the rep's answer clips, |scorecard|leaderboard| (clip rep-<answer>)",
    "rd": "the days with a calls clip, |20261109|20261110| (clip route-<yyyymmdd>)",
    "aw": "a section's word in clip names (brief, lastvisit)", "ac": "a section's letter in a store's au",
}


def golden_rows() -> list[dict]:
    with GOLDEN.open(encoding="utf-8", newline="") as handle:
        return [{"p": r["Phrase"], "vs": r["Viewer SM"], "lt": r["Locked To"], "ls": r["Last Store"],
                 "lc": r["Last Candidates"], "lsc": r["Last Section"], "cs": r["Call Store"], "cg": r["Call Log"],
                 "cm": r["Call Minutes"], "st": r["Expected Status"], "sk": r["Expected Store"],
                 "se": r["Expected Section"], "sc": r["Expected Candidates"], "el": r["Expected Line"],
                 "eo": r["Expected Outcome"], "ea": r["Expected Agreed By"]}
                for r in csv.DictReader(handle)]


def esc(text: str) -> str:
    """Text for the app's HTML (the app never escapes data text itself)."""
    return html.escape(str(text or ""), quote=False)


def fixed_html(text: str) -> str:
    """A fixed reply as HTML: the first paragraph is the reply line (bold); {placeholders} stay for the app to fill."""
    first, *rest = text.split("\n\n")
    return "".join([f"<div style='font-weight:600'>{esc(first)}</div>",
                    *(f"<div style='margin-top:10px'>{esc(p)}</div>" for p in rest)])


def line_html(text: str, severity: int) -> str:
    """One brief line, compact: red dot for a problem, green for good news. **Name** (the asker in the league table)
    is shown bold."""
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(text))
    if severity == 2:
        return f"<font color='#DC3232'>&#9679;</font> {body}<br>"
    if severity == 0:
        return f"<font color='#7FD8A6'>&#8226; {body}</font><br>"
    return f"&#8226; {body}<br>"


def rep_html(sm: dict, status: str, month: str, data_note: str) -> str:
    """A rep's own answer (KPIs, league table, till gaps, core range gaps) as the app shows it: the reply line, who,
    every line, the source note and the data note (agent_replies.rep_reply, as HTML)."""
    lines = (sm.get("sections") or {}).get(lookup.REP_SECTIONS[status]) or []
    body = "".join(line_html(l["text"], l["severity"]) for l in lines) or esc(replies.REP_EMPTY)
    return (f"<div style='font-weight:600'>{esc(lookup.REPLIES[status])}</div>"
            f"<div style='color:#A9B4C2;font-size:19px'>{esc(sm['sm'])} &#183; {esc(sm['team'])}</div>{body}"
            f"<div style='color:#A9B4C2;font-size:19px;margin-top:10px'>{esc(replies.REP_NOTES[status].format(month=month))}</div>"
            f"<div style='color:#6B7684;font-size:17px'>{esc(data_note)}</div>")


def route_tests(brief: dict) -> list[dict]:
    """Expected next call and calls with gaps for each rep on each route day (and before and after the window), with
    nothing open and with each of the day's first calls open: the app's self-test runs its own formulas on these."""
    days = sorted({c["date"] for c in brief["route"]})
    gaps = {s["key"]: len(s.get("kpi_gaps") or []) for s in brief["stores"]}
    before, after = "2026-01-01", "2099-12-31"
    out = []
    for sm in sorted({c["sm"] for c in brief["route"]}):
        calls = [{"key": c["key"], "date": c["date"], "order": int(c["order"])} for c in brief["route"] if c["sm"] == sm]
        for day in [before, *days, after]:
            todays = [c["key"] for c in calls if c["date"] == day][:2]
            for last in ["", *todays]:
                picked = lookup.next_call(calls, last, day)
                out.append({"sm": sm, "d": day, "l": last,
                            "nx": "" if picked is None else f"{picked[0]['key']}|{picked[1]}|{picked[2]}|{picked[0]['date']}",
                            "gp": "|".join(c["key"] for c in lookup.gap_calls(calls, gaps, day))})
    return out


def t_sorted(tiles: list[dict]) -> list[dict]:
    return sorted(tiles, key=lambda t: t["order"])


def summary(s: dict, visits: dict[str, tuple[str, ...]] | None = None, audio: str = "") -> dict:
    """A store's summary row (no tiles): what the picker, the route, the greeting, the candidates and the gap list show.
    It repeats the store's name and owners so the app needs no join at start. For calls: the length of its call
    checklist (cc) and its planned visit dates (vd: an Agreed with no day said is for the next one after today). For
    spoken replies: au, the letters of the sections with a clip (audio_index)."""
    return {"k": s["key"], "n": s["name"], "nh": esc(s["name"]), "sm": s["sm"], "kr": s.get("kpi_rep", ""),
            "rs": int(s["route_sort"]), "nv": s["next_visit"], "lb": s["label"], "vn": esc(s["visit_note"]),
            "ti": esc(s["top_issue"]), "tv": s["top_issue_severity"],
            "g": len(s.get("kpi_gaps") or []), "gn": esc(s.get("gap_note", "")),
            "ab": esc(" · ".join(part for part in (s["sm"], s["visit_note"], s["range_note"]) if part)
                      + (f" · in {s['kpi_rep']}'s KPI report" if s.get("kpi_rep") and s["kpi_rep"] != s["sm"] else "")),
            "cc": len(s.get("checklist") or []), "vd": "|".join((visits or {}).get(s["key"], ())), "au": audio}


def log_rows(store: dict) -> list[dict]:
    """A store's loggable lines (the app's log panel), in tile and line order, one per item (rep_brief_logic.item_of
    its rule: the same gap, or Product A at the tills, can be on Before, Priorities and Gaps, and an outcome is about the
    item, not the tile; step 2 build, 8 Nov 2026). An item on the call's checklist (brief.json "checklist", the same
    list Teams uses) is its checklist line: that section, rule and text, and cn, its number there. Any other item is its
    first line in tile order, with cn 0. A call sheet line brought back from an earlier visit (agreed, refused,
    wholesaler out of stock) is logged as the line it stands for, so an outcome on it supersedes the one carried."""
    listed = {logic.item_of(c["rule"]): c for c in store.get("checklist") or []}
    rows, seen = [], set()
    for tile in t_sorted(store["tiles"]):
        for line in tile["lines"]:
            if not logic.can_log_outcome(tile["section"], line["rule"]):
                continue
            target = line.get("carried") or {"section": tile["section"], "rule": line["rule"], "text": line["text"]}
            item = logic.item_of(target["rule"])
            if item in seen:
                continue
            seen.add(item)
            on_list = listed.get(item)
            if on_list:
                rows.append({"k": store["key"], "s": on_list["section"], "t": on_list["text"], "r": on_list["rule"],
                             "cn": on_list["number"]})
            else:
                rows.append({"k": store["key"], "s": target["section"], "t": target["text"], "r": target["rule"],
                             "cn": 0})
    return rows


def tiles_of(stores: list[dict]) -> tuple[list[dict], list[dict]]:
    tiles = [{"k": s["key"], "s": t["section"], "h": esc(t["headline"]), "c": esc(t["caption"]), "v": t["severity"],
              "o": t["order"], "l": "".join(line_html(l["text"], l["severity"]) for l in t["lines"])}
             for s in stores for t in t_sorted(s["tiles"])]
    log = [row for s in stores for row in log_rows(s)]
    return tiles, log


def tile_file(sm: str) -> str:
    """The name of a rep's tiles file in data/app (owners load it the first time one of the rep's stores is opened)."""
    return "tiles-" + re.sub(r"[^a-z0-9]+", "-", sm.lower()).strip("-")


def who_of(login: str) -> str:
    """A user's <who>: their login, lower case, with @ and . as hyphens (cara-quill-example-com). Their open file is
    open-<who> and their spoken replies are audio-<who>-<what>."""
    return login.strip().lower().replace("@", "-").replace(".", "-")


def open_file(login: str) -> str:
    """The name of a user's opening file in data/app: 'open-' and their login, lower case, with @ and . as hyphens. The
    app (build_app_screen.OPEN_NAME) and the file flow (deploy_app.file_flow_definition) work the same name out from the
    signed-in user's email; tests/test_app_data.py keeps the three in step."""
    return "open-" + who_of(login)


def clip_name(login: str, what: str) -> str:
    """A spoken reply's name: audio-<who>-<what>, e.g. audio-cara-quill-example-com-sto2071-brief."""
    return f"{CLIP_PREFIX}{who_of(login)}-{what}"


def servable_clip(name: str) -> bool:
    """A clip name ClientAIFile serves: audio-..., a plain name (no . / \\ : %) of at most MAX_CLIP_NAME characters."""
    return (name.startswith(CLIP_PREFIX) and len(name) <= MAX_CLIP_NAME
            and not any(character in name for character in NOT_IN_A_NAME))


def _moment(text: str) -> datetime:
    """An ISO time as local time without a zone (the brief's Built At is local time)."""
    moment = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    return moment.astimezone().replace(tzinfo=None) if moment.tzinfo else moment


def read_clips(folder: Path = AUDIO, built_at: str = "") -> tuple[set[str], str]:
    """The spoken replies the app may offer, and a note on what was left out: the clip names data/audio/manifest.json
    lists whose MP3 is in the folder and that ClientAIFile serves. None without a manifest, with one that can't be read,
    or with one built before built_at (this brief's Built At): those clips were made from older figures, and a spoken
    reply must never disagree with the brief on screen."""
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return set(), "no spoken replies yet (no data/audio/manifest.json)"
    try:
        found = json.loads(manifest.read_text(encoding="utf-8-sig"))
        clips, built = dict(found["clips"]), str(found.get("built") or "")
        stale = bool(built_at) and _moment(built) < _moment(built_at)
    except (OSError, ValueError, KeyError, TypeError) as problem:
        return set(), f"no spoken replies: data/audio/manifest.json can't be read ({problem})"
    if stale:
        return set(), (f"no spoken replies: data/audio/manifest.json was built {built}, before this brief ({built_at}); "
                       "build the clips again, then run this again")
    there = {path.stem for path in folder.glob("*.mp3")}
    names = {name for name in clips if servable_clip(name) and name in there}
    left_out = len(clips) - len(names)
    return names, (f"{len(names)} spoken replies" + (f"; {left_out} listed clips left out (no MP3, or a name "
                                                       "ClientAIFile wouldn't serve)" if left_out else ""))


def audio_index(brief: dict, clips: set[str]) -> tuple[dict[tuple[str, str], str], dict[str, dict]]:
    """Which clips exist, from their names: ({(rep, store key): the letters of its sections with a clip under that rep's
    <who>}, {rep: their me.audio row: who, answer clips (rc) and calls days (rd)}). A name that isn't a rep's, or names
    no store, section, answer or day, is left out."""
    whos = {rep["sm"]: who_of(rep["login"]) for rep in brief["sms"] if rep.get("login")}
    keys = {s["key"].lower(): s["key"] for s in brief["stores"]}
    letters = {word: letter for word, letter in AUDIO_SECTIONS.values()}
    stores: dict[tuple[str, str], set[str]] = {}
    answers: dict[str, set[str]] = {rep: set() for rep in whos}
    days: dict[str, set[str]] = {rep: set() for rep in whos}
    for name in clips:
        rep = next((sm for sm, who in whos.items() if name.startswith(f"{CLIP_PREFIX}{who}-")), None)
        if rep is None:
            continue
        what = name[len(CLIP_PREFIX) + len(whos[rep]) + 1:]
        if what.startswith(REP_CLIP) and what[len(REP_CLIP):] in lookup.REP_SECTIONS:
            answers[rep].add(what[len(REP_CLIP):])
        elif what.startswith(ROUTE_CLIP) and re.fullmatch(r"20\d{6}", what[len(ROUTE_CLIP):]):
            days[rep].add(what[len(ROUTE_CLIP):])
        else:
            key, _, word = what.rpartition("-")
            if key in keys and word in letters:
                stores.setdefault((rep, keys[key]), set()).add(letters[word])

    def listed(values: set[str], order) -> str:
        return "|" + "|".join(sorted(values, key=order)) + "|" if values else ""
    rows = {rep: {"sm": rep, "who": who, "rc": listed(answers[rep], list(lookup.REP_SECTIONS).index),
                  "rd": listed(days[rep], str)} for rep, who in whos.items()}
    return {at: "".join(sorted(found)) for at, found in stores.items()}, rows


def owner_logins() -> list[str]:
    """The owners (config/tenant.json access.owners), lower case: they open every store."""
    return _access_logins("owners")


def manager_logins() -> list[str]:
    """The managers (config/tenant.json access.managers), lower case: they open every store too, without the owners'
    View as and self-test (7 Nov 2026: a colleague)."""
    return _access_logins("managers")


def _access_logins(role: str) -> list[str]:
    try:
        listed = json.loads(TENANT.read_text(encoding="utf-8")).get("access", {}).get(role, [])
    except (OSError, ValueError):
        listed = []
    return sorted({str(login).strip().lower() for login in listed if str(login).strip()})


def owners() -> str:
    """'|login|login|' of the owners, or '' if none are listed."""
    logins = owner_logins()
    return "|" + "|".join(logins) + "|" if logins else ""


def managers() -> str:
    """'|login|login|' of the managers, or '' if none are listed."""
    logins = manager_logins()
    return "|" + "|".join(logins) + "|" if logins else ""


def shared(brief: dict) -> dict:
    """What every opening file carries: the build, the rules and texts, the lookup tables, and every store's name and
    owners (no figures)."""
    build = brief["build"]
    found = brief["lookup"]
    texts = {**replies.fixed_replies(), **{f"title|{k}": v for k, v in lookup.REPLY_TITLES.items()},
             **{f"reply|{k}": v for k, v in lookup.REPLIES.items()}, **{f"ask|{k}": v for k, v in lookup.ASK_PHRASES.items()}}
    allowed = sorted(lookup.FOLLOW_UP_WORDS | {w for r in found["intents"] for w in r["Match"].split(" ")})
    chains = lookup.LookupTables({}, found["aliases"], found["intents"], found["word_map"])
    return {
        "v": VERSION, "owners": owners(), "managers": managers(),
        "build": {"builtAt": build["Built At"], "windowStart": build["Window Start"], "windowEnd": build["Window End"],
                  "planEnd": build["Plan End"], "dataMonth": build["Data Month"], "dataNote": build["Data Note"],
                  "team": build["Pilot"]},
        "rules": {"defaultSection": lookup.DEFAULT_SECTION, "maxCandidates": lookup.MAX_CANDIDATES,
                  "maxGapCalls": lookup.MAX_GAP_CALLS, "staleDays": replies.STALE_DAYS,
                  "noStore": [{"s": s, "st": lookup.NO_STORE_STATUS[s], "ss": lookup.STORE_SECTION_FOR.get(s, lookup.DEFAULT_SECTION)}
                              for s in sorted(lookup.NO_STORE_SECTIONS)],
                  "fallback": [{"s": s, "st": st} for s, st in sorted(lookup.ROUTE_FALLBACK.items())],
                  "repSections": list(lookup.REP_SECTIONS),
                  "dayWords": [{"w": w, "o": i} for i, w in enumerate(lookup.DAY_WORDS)],
                  # Chains in naming order (o), how a reply names them (d); picking from a list by its number.
                  "chains": [{"w": c, "d": lookup.CHAIN_NAMES[c], "o": i} for i, c in enumerate(lookup.CHAINS)],
                  "pick": [{"w": w, "n": n} for w, n in lookup.PICK_WORDS.items()],
                  "pickFiller": sorted(lookup.PICK_FILLER),
                  "outcomeSections": list(logic.OUTCOME_SECTIONS), "infoRules": sorted(logic.INFO_RULES),
                  "outcomes": list(logic.OUTCOME_CHOICES), "looksWrong": logic.LOOKS_WRONG,
                  # Call commands (step 2, part D): the words store_lookup.call_command reads.
                  "call": {"start": lookup.CALL_START_SECTION, "section": lookup.CALL_SECTION,
                           "outcomeWords": [{"w": w, "o": o} for w, o in lookup.OUTCOME_WORDS.items()],
                           "filler": sorted(lookup.CALL_FILLER), "end": lookup.end_phrases(found["word_map"]),
                           "months": [{"w": w, "n": n} for w, n in lookup.MONTH_WORDS.items()],
                           "agreedDays": lookup.AGREED_DEFAULT_DAYS},
                  # Spoken replies (step 3): each store section's word in clip names and its letter in a store's au.
                  "audio": {"sections": [{"s": section, "aw": word, "ac": letter}
                                         for section, (word, letter) in AUDIO_SECTIONS.items()]}},
        "texts": [{"k": k, "t": v} for k, v in texts.items()],
        "html": [{"k": k, "t": fixed_html(v)} for k, v in replies.fixed_replies().items() if "\n\n" in v],
        "sections": [{"s": s, "o": o, "t": logic.TILE_TITLES[s]} for s, o in logic.SECTION_ORDER.items()],
        "wordMap": [{"h": h, "m": m} for h, m in found["word_map"].items()],
        # rk: one number that sorts exactly as store_lookup ranks a match (most words, then most characters, then
        # table order for intents; lowest kind, then most words, then most characters for aliases).
        "intents": [{"m": r["Match"], "s": r["Section"], "o": int(r["Order"]),
                     "rk": -len(r["Match"].split(" ")) * 1_000_000 - len(r["Match"]) * 1_000 + int(r["Order"])}
                    for r in found["intents"]],
        "allowed": allowed,
        "aliases": [{"a": r["Alias"], "k": r["StoreKey"], "n": int(r["Kind"]),
                     "rk": int(r["Kind"]) * 1_000_000 - len(r["Alias"].split(" ")) * 1_000 - len(r["Alias"])}
                    for r in found["aliases"]],
        "directory": [{"k": s["key"], "n": s["name"], "nh": esc(s["name"]), "sm": s["sm"], "kr": s.get("kpi_rep", ""),
                       "rs": int(s["route_sort"]), "ch": chains.chain_text(s["key"])} for s in brief["stores"]],
        "sms": [{"sm": s["sm"], "login": (s.get("login") or "").lower(), "team": s["team"], "pl": bool(s.get("planned")),
                 "file": tile_file(s["sm"])} for s in brief["sms"]],
    }


def mine(brief: dict, rep: str) -> list[dict]:
    """The stores a rep may open: those they own on the journey plan or in the KPI report."""
    return [s for s in brief["stores"] if rep in (s["sm"], s.get("kpi_rep"))]


def route_rows(brief: dict, rep: str = "") -> list[dict]:
    gaps = {s["key"]: len(s.get("kpi_gaps") or []) for s in brief["stores"]}
    return [{"sm": c["sm"], "d": c["date"], "o": int(c["order"]), "k": c["key"], "g": gaps[c["key"]]}
            for c in brief["route"] if not rep or c["sm"] == rep]


def answers(brief: dict, sms: list[dict]) -> list[dict]:
    month, note = brief["build"]["Data Month"], brief["build"]["Data Note"]
    return [{"sm": sm["sm"], "st": status, "t": rep_html(sm, status, month, note)}
            for sm in sms for status in lookup.REP_SECTIONS]


def app_parts(brief: dict, clips: set[str] | frozenset[str] = frozenset()) -> dict[str, dict]:
    """Every file in data/app, by name (without .json). clips: the spoken replies the app may offer (read_clips)."""
    core = shared(brief)
    reps = {s["sm"]: s for s in brief["sms"]}
    files = {sm: tile_file(sm) for sm in reps}
    if len(set(files.values())) != len(files):
        raise SystemExit("Two reps' names give the same tiles file name: " + ", ".join(sorted(files)))
    unknown = sorted({s["sm"] for s in brief["stores"]} - set(reps))
    if unknown:
        raise SystemExit("Stores belong to reps missing from the rep list: " + ", ".join(unknown))
    parts: dict[str, dict] = {"tests": {"v": VERSION, "golden": golden_rows(), "routeTests": route_tests(brief),
                                        "dayTests": [{"t": today, "w": word,
                                                      "d": lookup.day_date(word, date.fromisoformat(today)).isoformat()}
                                                     for today in ("2026-11-09", "2026-11-10", "2026-11-14", "2026-11-15")
                                                     for word in lookup.DAY_WORDS]}}
    for sm, name in files.items():
        tiles, log = tiles_of([s for s in brief["stores"] if s["sm"] == sm])
        parts[name] = {"v": VERSION, "sm": sm, "tiles": tiles, "log": log}
    # The league table is the team's: every rep's file carries it (each rep's own row in bold in their copy).
    opening_names = [open_file(rep["login"]) for rep in reps.values() if rep.get("login")]
    if len(set(opening_names)) != len(opening_names):
        raise SystemExit("Two reps' logins give the same open file name")
    # ClientAIFile gives a rep the clips whose names start audio-<who>-: no rep's <who>- may start another's.
    whos = [who_of(rep["login"]) + "-" for rep in reps.values() if rep.get("login")]
    if any(a != b and a.startswith(b) for a in whos for b in whos):
        raise SystemExit("One rep's login starts another's, so the file flow would give one rep the other's clips")
    visits = replies.visit_dates(brief)
    spoken, heard = audio_index(brief, set(clips))
    for sm, rep in reps.items():
        if not rep.get("login"):
            continue
        stores = mine(brief, sm)
        tiles, log = tiles_of(stores)
        parts[open_file(rep["login"])] = {**core, "me": {
            "sm": sm, "stores": [summary(s, visits, spoken.get((sm, s["key"]), "")) for s in stores], "tiles": tiles,
            "log": log, "route": route_rows(brief, sm), "answers": answers(brief, [rep]), "audio": [heard[sm]]}}
    # Owners and managers hear the store's rep: each store's au is its owner's clips, and every rep's row is there.
    everything = {"sm": "", "stores": [summary(s, visits, spoken.get((s["sm"], s["key"]), "")) for s in brief["stores"]],
                  "tiles": [], "log": [], "route": route_rows(brief), "answers": answers(brief, brief["sms"]),
                  "audio": [heard[sm] for sm in reps if sm in heard]}
    for login in owner_logins() + manager_logins():
        if open_file(login) in parts:
            raise SystemExit(f"{login} is a rep, or both an owner and a manager; config/tenant.json access is for non-reps")
        parts[open_file(login)] = {**core, "me": everything}
    bad = [name for name in parts if not 0 < len(name) <= MAX_NAME or any(c in name for c in NOT_IN_A_NAME)]
    if bad:
        raise SystemExit("File names ClientAIFile would refuse: " + ", ".join(bad))
    return parts


def dump(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def build(brief_path: Path = BRIEF, folder: Path = OUT, audio: Path = AUDIO) -> dict[str, int]:
    """Write the app's files, overwritten in place (OneDrive keeps their ids); a file no longer built is removed. The
    spoken replies offered are those in audio (read_clips); what was found is printed."""
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    clips, note = read_clips(audio, brief["build"]["Built At"])
    print(note)
    parts = app_parts(brief, clips)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.json"):
        if old.stem not in parts:
            old.unlink()
    sizes = {}
    for name, part in parts.items():
        text = dump(part)
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
        sizes[name] = len(text.encode("utf-8"))
    return sizes


if __name__ == "__main__":
    sizes = build()
    opening = {name: size for name, size in sizes.items() if name.startswith("open-")}
    print(f"{len(sizes)} files in {OUT.relative_to(ROOT)}: {len(opening)} opening files "
          f"({min(opening.values()) / 1e3:.0f} to {max(opening.values()) / 1e3:.0f} KB), "
          f"tiles {sum(v for k, v in sizes.items() if k.startswith('tiles-')) / 1e6:.1f} MB in total, "
          f"tests {sizes['tests'] / 1e3:.0f} KB")
