"""VoiceAI's replies: fixed text with light Markdown, built from data/brief.json.

The agent never words anything itself. The Office Script (agent_kit/VoiceAIAnswer.ts) runs the fixed lookup and
sends one of the texts written here: a store's brief (whole or one tile) is pre-written per store and section, a rep's
own answers (KPIs, league table, gap reports) per rep, and the candidate and route replies are put together from parts
written here. answer() is the reference the script is tested against (tests/test_agent_kit.py). The first line of
every reply is store_lookup.reply_line(...), which the agent evaluation files check; a call command's reply starts with
the line its own text here gives ("Logged: ...", "Call ended at ...", "You're on a call here", "No call open", or the
store's Call sheet line for a call start).

Locked access (decided 6 Nov 2026): a rep opens only their own stores (the journey plan's or the KPI report's) and
their own answers; the league table is the team's. Owners and managers open everything. Anyone else gets the help
text or OUTSIDER_LINE, never a figure.

Calls (step 2 design, part D, 7 Nov 2026): "start call" answers with the store's call sheet, the call's numbered
checklist and how to log ("start call" at the store whose call is already open gives the checklist again, with how
long it's been open); "2 agreed Friday" logs an outcome against a checklist line (the agent flow saves it to the
VoiceAI Outcomes list); "end call" sums up the outcomes logged in the call (call_log: the flow reads them back from
that list) and its minutes; with no call open, an end or an outcome says to start the call first. Each reply carries
buttons for Teams (an Adaptive Card under the reply): groups separated by "##", buttons by "||", each button's title
and the text it sends by "|".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import rep_brief_logic as logic
import store_lookup as lookup

RED = "🔴"
WARN = "⚠️"
CANDIDATES_NOTE = "More than one of your stores matches, so I won't guess:"
CANDIDATES_TIP = 'Reply with its number, e.g. "1", or the store code and your question, e.g. "{example}".'
OTHERCHAIN_NOTE = "Did you mean one of these? I won't guess:"
HELP_LINES = (
    "Say the store and what you need, e.g. \"I'm at Bannerc Ardee, what do I need to know?\", \"STO2071 core range\" "
    "or \"my calls today\".",
    "Once a store is open, just ask \"what's missing?\" or \"last visit?\". \"Next store\" opens your next call.",
    "For yourself: \"my KPIs\", \"league table\", \"till gaps\", \"core range gaps\" or \"my calls Thursday\".",
    "Every answer comes straight from this week's brief and the published KPI report. If more than one store could "
    "match, I'll ask rather than guess.",
)
NONE_LINE = 'Try the store name and town, or the store code (STO…). Say "help" for examples.'
NOCHAIN_LINE = "None of your stores are in {place} either. " + NONE_LINE
NOT_YOURS_LINE = ("{what} on another rep's list, so I can't show its figures. Ask about one of your own stores, or say "
                  "\"my calls\".")
OUTSIDER_LINE = ("Your sign-in isn't on VoiceAI's team list, so I can't show store or rep figures. Ask the AGENCY BI "
                 "team for access.")
NOT_REP = "That's a rep's own answer, and your sign-in isn't a rep's. Ask about any store instead."
ROUTE_NONE = "No calls planned in the next two weeks."
ROUTE_DAY_NONE = "No calls planned on {day}."
ROUTE_NO_PLAN = "There's no dated journey plan for your team in the brief, so I can't list calls. Ask about any store."
ROUTE_TIP = "Ask about any of them by name or store code."
NEXT_NONE = "No more calls planned in this brief."
NEXT_NOTE = "Next call: {day} · {number} of {count}"
GAPS_INTRO = "{count} still to visit from {day}, in call order:"
GAPS_NONE = "None of your calls still to visit from {day} has a KPI gap in this month's figures."
GAPS_MORE = "+{count} more"
REP_NOTES = {
    "scorecard": "From the published {month} league table (its KPI workings), as your KPI report scores them.",
    "leaderboard": "As published in the {month} league table. Year to date: each month's final score.",
    "tillgaps": "From your {month} KPI report: stores checked without Product A at the tills, and stores lost.",
    "coregaps": "From your {month} KPI report: stores missing a core range line (Bannerd: from till sales).",
}
REP_EMPTY = "No figures for you in this build."
STALE_DAYS = 8
STALE_ENDED = WARN + " This brief ran out on {day}, so calls and figures may be out of date."
STALE_OLD = WARN + " This brief was built on {day} ({days} days ago), so figures may be out of date."
SECTION_KEY = "{key}|{section}"
REP_KEY = "{status}|{sm}"
ROLES = ("owner", "manager")
# The agent's name in Teams and Copilot Studio, and the app's.
AGENT_NAME = "VoiceAI"
# Sent by the agent's Conversation Start topic. No curly braces: Copilot Studio would read them as a formula.
CONVERSATION_START = (f"Hi, I'm {AGENT_NAME}. Ask about any of your stores, for example \"I'm at Bannerc Ardee, what "
                      "do I need to know?\", or about yourself: \"my KPIs\", \"league table\" or \"till gaps\". I give "
                      "the figures exactly as published, and if more than one store could match, I'll ask rather "
                      "than guess.")
# Sent by the agent flow when the Office Script can't run (Excel busy, file being replaced): never a made-up answer.
FLOW_ERROR_REPLY = "I couldn't reach this week's brief just now. Please try again in a minute."
# Calls (step 2 design, part D, 7 Nov 2026). {placeholders} are filled in by the script and the app as here.
CALL_CHECKLIST_HEAD = "This call's checklist"
CALL_TIP = 'Tap an outcome, or say e.g. "1 agreed Friday". Say "end call" when you leave.'
CALL_EMPTY = 'Nothing to log on this call: no asks on the call sheet or in Priorities. Say "end call" when you leave.'
OUTCOME_LOGGED = "Logged: {number}. {line} → {outcome}"
AGREED_FOR = "Agreed for {day}"
OUTCOME_RANGE_HEAD = "There's no line {number} on this call's checklist"
OUTCOME_RANGE = 'Its lines are numbered 1 to {count}. Say the number and the outcome, e.g. "1 fixed".'
OUTCOME_RANGE_ONE = 'It has one line, number 1. Say e.g. "1 fixed".'
OUTCOME_RANGE_EMPTY = 'It has no lines, so there\'s nothing to log. Say "end call" when you leave.'
CALL_ENDED = "Call ended at {store}"
CALL_ENDED_AFTER = "Call ended at {store} after {minutes}"
# "start call" at the store whose call is already open (callopen, 8 Nov 2026): not a new start.
CALL_OPEN = "You're on a call here."
CALL_OPEN_MINUTES = "You're on a call here: {minutes} so far."
# An end or outcome command with no call open (nocall, 8 Nov 2026).
NO_CALL_HEAD = "No call open"
NO_CALL_LINE = 'Say "start call" at the store first, then the line\'s number and the outcome, e.g. "1 fixed".'
# Every count is shown, zeros too ("pick one style and test it": step 2 design, D in detail).
CALL_COUNTS = ("Fixed {Fixed}, agreed {Agreed}{dates}, refused {Refused}, wholesaler out of stock "
               "{Wholesaler out of stock}, not now {Not now}.")
CALL_DATES = " (for {days})"
CALL_NOTHING = "Nothing logged on this call."
BUTTON_START, BUTTON_END, BUTTON_NEXT = "Start call|start call", "End call|end call", "Next store|next store"
BUTTON_LINE = ("{n} Fixed|{n} fixed||{n} Agreed|{n} agreed||{n} Refused|{n} refused||{n} Out of stock|{n} out of stock"
               "||{n} Not now|{n} not now")
BUTTON_GROUPS = "##"
CALL_MINUTES_RE = re.compile(r"[0-9]{1,5}")
ISO_DAY_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def day_label(iso: str) -> str:
    day = date.fromisoformat(str(iso)[:10])
    return f"{day:%a} {day.day} {day:%b}"


def plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def line_item(line: dict) -> str:
    text = line["text"]
    if line["severity"] == 2:
        text = f"{RED} {text}"
    elif line["severity"] == 0:
        text = f"_{text}_"
    if line.get("link"):
        text += f" · [Photo]({line['link']})"
    return f"- {text}"


def tile_block(tile: dict) -> str:
    flag = f"{RED} " if tile["severity"] == 2 else ""
    parts = [f"**{flag}{tile['title']}: {tile['headline']}**"]
    if tile["caption"]:
        parts.append(tile["caption"])
    block = "\n\n".join(parts)
    if tile["lines"]:
        block += "\n\n" + "\n".join(line_item(line) for line in tile["lines"])
    return block


def store_reply(store: dict, section: str, data_note: str, month: str = "") -> str:
    tiles = sorted(store["tiles"], key=lambda tile: tile["order"])
    shown = tiles if section == lookup.DEFAULT_SECTION else [t for t in tiles if t["section"] == section]
    head = lookup.reply_line("store", store["key"], store["name"], section)
    about = " · ".join(part for part in (store["sm"], store["visit_note"], store["range_note"]) if part)
    if store.get("kpi_rep") and store["kpi_rep"] != store["sm"]:
        about += f" · in {store['kpi_rep']}'s {month} KPI report".replace("  ", " ")
    return "\n\n".join([head, about, *(tile_block(tile) for tile in shown), f"_{data_note}_"])


def option_line(store: dict) -> str:
    return f"{store['name']} ({store['key']}) · {store['sm']} · {store['visit_note']}"


def route_reply(day: str, calls: list[dict], stores: dict[str, dict]) -> str:
    lines = []
    for call in sorted(calls, key=lambda c: c["order"]):
        store = stores[call["key"]]
        issue = store["top_issue"]
        if issue and store["top_issue_severity"] == 2:
            issue = f"{RED} {issue}"
        lines.append(f"{call['order']}. **{store['name']} ({store['key']})**" + (f" · {issue}" if issue else ""))
    return "\n\n".join([lookup.REPLIES["route"], f"{day_label(day)}: {plural(len(calls), 'call')} planned.",
                        "\n".join(lines), ROUTE_TIP])


def rep_reply(sm: dict, status: str, month: str, data_note: str) -> str:
    """A rep's own answer ("my KPIs", the league table, the till and core range gap reports), pre-written per rep from
    the builder's lines (brief sms[].sections)."""
    about = f"{sm['sm']} · {sm['team']}"
    lines = (sm.get("sections") or {}).get(lookup.REP_SECTIONS[status]) or []
    body = "\n".join(line_item(line) for line in lines) if lines else REP_EMPTY
    return "\n\n".join([lookup.REPLIES[status], about, body, REP_NOTES[status].format(month=month), f"_{data_note}_"])


def gap_line(number: int, call: dict, store: dict) -> str:
    return f"{number}. **{store['name']} ({store['key']})** · {day_label(call['date'])} · {store['gap_note']}"


def fixed_replies() -> dict[str, str]:
    """Replies and reply parts that don't depend on a store or route (the script reads them by these keys and fills
    in the {placeholders})."""
    replies = {
        "help": "\n\n".join([lookup.REPLIES["help"], *HELP_LINES]),
        "none": f"{lookup.REPLIES['none']}\n\n{NONE_LINE}",
        "notyours": f"{lookup.REPLIES['notyours']}\n\n{NOT_YOURS_LINE}",
        "outsider": f"{lookup.REPLIES['outsider']}\n\n{OUTSIDER_LINE}",
        "route-none": f"{lookup.REPLIES['route']}\n\n{ROUTE_NONE}",
        "route-day-none": f"{lookup.REPLIES['route']}\n\n{ROUTE_DAY_NONE}",
        "route-no-plan": f"{lookup.REPLIES['route']}\n\n{ROUTE_NO_PLAN}",
        "candidates-head": f"{lookup.REPLIES['candidates']}\n\n{CANDIDATES_NOTE}",
        "candidates-tip": CANDIDATES_TIP,
        "otherchain-head": f"{lookup.REPLIES['otherchain']}\n\n{OTHERCHAIN_NOTE}",
        "nochain": f"{lookup.REPLIES['nochain']}\n\n{NOCHAIN_LINE}",
        "next-none": f"{lookup.REPLIES['next']}\n\n{NEXT_NONE}",
        "next-no-plan": f"{lookup.REPLIES['next']}\n\n{ROUTE_NO_PLAN}",
        "next-note": NEXT_NOTE,
        "gaps-none": f"{lookup.REPLIES['gaps']}\n\n{GAPS_NONE}",
        "gaps-no-plan": f"{lookup.REPLIES['gaps']}\n\n{ROUTE_NO_PLAN}",
        "gaps-head": f"{lookup.REPLIES['gaps']}\n\n{GAPS_INTRO}",
        "gaps-more": GAPS_MORE,
        "route-tip": ROUTE_TIP,
        "stale-ended": STALE_ENDED,
        "stale-old": STALE_OLD,
        "callstart-head": CALL_CHECKLIST_HEAD,
        "callstart-tip": CALL_TIP,
        "callstart-empty": CALL_EMPTY,
        "outcome": OUTCOME_LOGGED,
        "outcome-agreed": AGREED_FOR,
        "outcome-range": f"{OUTCOME_RANGE_HEAD}\n\n{OUTCOME_RANGE}",
        "outcome-range-one": f"{OUTCOME_RANGE_HEAD}\n\n{OUTCOME_RANGE_ONE}",
        "outcome-range-empty": f"{OUTCOME_RANGE_HEAD}\n\n{OUTCOME_RANGE_EMPTY}",
        "callend": CALL_ENDED,
        "callend-after": CALL_ENDED_AFTER,
        "callend-counts": CALL_COUNTS,
        "callend-dates": CALL_DATES,
        "callend-nothing": CALL_NOTHING,
        "callopen": CALL_OPEN,
        "callopen-minutes": CALL_OPEN_MINUTES,
        "nocall": f"{NO_CALL_HEAD}\n\n{NO_CALL_LINE}",
        "buttons-start": BUTTON_START,
        "buttons-end": BUTTON_END,
        "buttons-next": BUTTON_NEXT,
        "buttons-line": BUTTON_LINE,
    }
    # A rep-level question from a sign-in that isn't a rep's (an owner or a manager).
    for status in ("route", "next", "gaps", *lookup.REP_SECTIONS):
        replies[f"{status}-not-rep"] = f"{lookup.REPLIES[status]}\n\n{NOT_REP}"
    return replies


def visit_dates(brief: dict) -> dict[str, tuple[str, ...]]:
    """Each store's planned visit dates (ISO, in order, each once) from the brief's route, whoever's route it's on."""
    found: dict[str, set[str]] = {}
    for call in brief["route"]:
        found.setdefault(call["key"], set()).add(call["date"])
    return {key: tuple(sorted(days)) for key, days in found.items()}


def lookup_stores(brief: dict) -> dict[str, dict]:
    """The lookup's store rows (store_lookup.LookupTables.stores), with what calls need: the length of each store's call
    checklist (brief.json "checklist") and its planned visits."""
    visits = visit_dates(brief)
    return {s["key"]: {"Store Name": s["name"], "SM": s["sm"], "KPI Rep": s.get("kpi_rep", ""),
                       "Route Sort": s["route_sort"], "Checklist": len(s.get("checklist") or []),
                       "Visits": visits.get(s["key"], ())} for s in brief["stores"]}


def call_buttons(lines: int) -> str:
    """A call start's buttons: the five outcomes for each checklist line (a row each in Teams), then End call."""
    return BUTTON_GROUPS.join([BUTTON_LINE.replace("{n}", str(number)) for number in range(1, lines + 1)] + [BUTTON_END])


def call_minutes(text: str) -> int | None:
    """The call's minutes as the topic passes them (whole minutes since the call started), or None if not a number."""
    text = str(text or "")
    return int(text) if CALL_MINUTES_RE.fullmatch(text) else None


def call_log_counts(call_log: str) -> tuple[dict[str, int], list[str]]:
    """The outcomes logged in this call, from the topic's call log ("|Fixed|Agreed:2026-11-13|..."): how many of each,
    and the days agreed (ISO). Anything else in the log is ignored; an Agreed with no real day (yyyy-mm-dd, from 2000)
    counts, without a day."""
    counts = {outcome: 0 for outcome in logic.OUTCOME_CHOICES}
    days: list[str] = []
    for item in str(call_log or "").split("|"):
        outcome, _, day = item.partition(":")
        if outcome not in counts:
            continue
        counts[outcome] += 1
        if outcome == "Agreed" and ISO_DAY_RE.fullmatch(day) and day >= "2000-01-01":
            try:
                date.fromisoformat(day)
            except ValueError:
                continue
            days.append(day)
    return counts, days


def call_checklist_text(replies: dict[str, str], store: dict) -> str:
    """The call's numbered checklist and how to log an outcome (or that there's nothing to log)."""
    items = store.get("checklist") or []
    if not items:
        return replies["callstart-empty"]
    numbered = "\n".join(f"{number}. {item['text']}" for number, item in enumerate(items, start=1))
    return "\n\n".join([f"**{replies['callstart-head']}**", numbered, replies["callstart-tip"]])


def call_start_reply(replies: dict[str, str], store: dict) -> str:
    """The store's call sheet, then the call's numbered checklist and how to log an outcome."""
    sheet = replies[SECTION_KEY.format(key=store["key"], section=lookup.CALL_SECTION)]
    return "\n\n".join([sheet, call_checklist_text(replies, store)])


def call_open_reply(replies: dict[str, str], store: dict, minutes_text: str) -> str:
    """A start call where that store's call is already open: how long it's been open (when known), then the checklist
    again."""
    minutes = call_minutes(minutes_text)
    head = (replies["callopen"] if minutes is None else
            replies["callopen-minutes"].replace("{minutes}", plural(minutes, "minute")))
    return "\n\n".join([head, call_checklist_text(replies, store)])


def outcome_reply(replies: dict[str, str], number: int, item: dict, outcome: str, agreed: str) -> str:
    said = replies["outcome-agreed"].replace("{day}", day_label(agreed)) if outcome == "Agreed" else outcome
    return (replies["outcome"].replace("{number}", str(number)).replace("{outcome}", said)
            .replace("{line}", item["text"]))


def outcome_range_reply(replies: dict[str, str], number: int, lines: int) -> str:
    key = "outcome-range" if lines > 1 else "outcome-range-one" if lines == 1 else "outcome-range-empty"
    return replies[key].replace("{number}", str(number)).replace("{count}", str(lines))


def call_end_reply(replies: dict[str, str], store: dict, call_log: str, minutes_text: str) -> str:
    """Where the call ended and after how long, then how many of each outcome were logged, with the days agreed."""
    where = f"{store['name']} ({store['key']})"
    minutes = call_minutes(minutes_text)
    head = (replies["callend"].replace("{store}", where) if minutes is None else
            replies["callend-after"].replace("{store}", where).replace("{minutes}", plural(minutes, "minute")))
    counts, days = call_log_counts(call_log)
    if not sum(counts.values()):
        return "\n\n".join([head, replies["callend-nothing"]])
    body = replies["callend-counts"]
    for outcome, count in counts.items():
        body = body.replace("{" + outcome + "}", str(count))
    agreed = ", ".join(day_label(day) for day in sorted(set(days)))
    body = body.replace("{dates}", replies["callend-dates"].replace("{days}", agreed) if agreed else "")
    return "\n\n".join([head, body])


@dataclass
class AgentData:
    tables: lookup.LookupTables
    stores: dict[str, dict]
    replies: dict[str, str]
    routes: dict[tuple[str, str], str]
    logins: dict[str, str]                                       # login (lower case) -> rep
    built_at: str
    calls: dict[str, list[dict]] = field(default_factory=dict)   # rep -> planned calls (key, date, order)
    window_start: str = ""
    window_end: str = ""
    access: dict[str, str] = field(default_factory=dict)         # login (lower case) -> owner | manager
    planned_reps: frozenset = frozenset()                        # reps with a dated journey plan in the brief
    _visible: dict[str, frozenset] = field(default_factory=dict)

    def visible_for(self, rep: str) -> frozenset:
        """The stores a rep may open: those they own on the plan or in the KPI report."""
        if rep not in self._visible:
            self._visible[rep] = frozenset(key for key, row in self.tables.stores.items()
                                           if rep in (row["SM"], row["KPI Rep"]))
        return self._visible[rep]


def agent_data(brief: dict, access: dict[str, str] | None = None) -> AgentData:
    """access: login -> "owner" | "manager" (config/tenant.json "access"); those sign-ins open every store."""
    stores = {store["key"]: store for store in brief["stores"]}
    found = brief["lookup"]
    tables = lookup.LookupTables(lookup_stores(brief), found["aliases"], found["intents"], found["word_map"])
    note = brief["build"]["Data Note"]
    month = brief["build"]["Data Month"]
    replies = fixed_replies()
    for store in brief["stores"]:
        for section in lookup.REPLY_TITLES:
            replies[SECTION_KEY.format(key=store["key"], section=section)] = store_reply(store, section, note, month)
    for sm in brief["sms"]:
        for status in lookup.REP_SECTIONS:
            replies[REP_KEY.format(status=status, sm=sm["sm"])] = rep_reply(sm, status, month, note)
    by_day: dict[tuple[str, str], list[dict]] = {}
    calls: dict[str, list[dict]] = {}
    for call in brief["route"]:
        by_day.setdefault((call["sm"], call["date"]), []).append(call)
        calls.setdefault(call["sm"], []).append({"key": call["key"], "date": call["date"], "order": int(call["order"])})
    routes = {key: route_reply(key[1], day_calls, stores) for key, day_calls in sorted(by_day.items())}
    logins = {sm["login"].lower(): sm["sm"] for sm in brief["sms"] if sm.get("login")}
    build = brief["build"]
    roles = {str(login).strip().lower(): role for login, role in (access or {}).items() if role in ROLES}
    return AgentData(tables, stores, replies, routes, logins, build["Built At"], calls, build["Window Start"],
                     build["Window End"], roles, frozenset(sm["sm"] for sm in brief["sms"] if sm.get("planned")))


def access_map(tenant: dict) -> dict[str, str]:
    """config/tenant.json "access" as login -> role (lower case)."""
    block = tenant.get("access") or {}
    out = {str(login).strip().lower(): "manager" for login in block.get("managers") or []}
    out.update({str(login).strip().lower(): "owner" for login in block.get("owners") or []})
    return out


def stale_warning(data: AgentData, today: str) -> str:
    """A warning when the brief's window has ended or it was built more than STALE_DAYS ago ("" otherwise)."""
    if today > data.window_end:
        return data.replies["stale-ended"].replace("{day}", day_label(data.window_end))
    age = (date.fromisoformat(today) - date.fromisoformat(data.built_at[:10])).days
    if age > STALE_DAYS:
        return data.replies["stale-old"].replace("{day}", day_label(data.built_at)).replace("{days}", str(age))
    return ""


def with_note(reply: str, note: str) -> str:
    """The note as the reply's second paragraph (the first line stays the reply line)."""
    if not note:
        return reply
    head, _, rest = reply.partition("\n\n")
    return "\n\n".join(part for part in (head, note, rest) if part)


ANSWER_FIELDS = ("status", "store", "section", "candidates", "reply", "sm", "build", "outcome", "agreedBy",
                 "lineSection", "lineRule", "lineText", "buttons", "storeName")


def answer(data: AgentData, text: str, login: str = "", last_store: str = "", today: str = "",
           last_candidates: str = "", last_section: str = "", call_store: str = "", call_log: str = "",
           call_minutes_text: str = "") -> dict:
    """What the agent replies to one message: the reference for agent_kit/VoiceAIAnswer.ts. today is the rep's date
    (ISO); without it the brief's first day is used. A rep's lookup sees only their own stores; owners and managers
    see every store; any other sign-in gets the help text or the outsider reply. last_candidates ("STO1|STO2", the list
    just shown) and last_section let "2" or "the second one" pick from that list. call_store, call_log and
    call_minutes_text are the call open for this sign-in, blank when there's none: the agent flow finds them in the
    VoiceAI Asks and Outcomes lists (deploy_agent.flow_clientdata) and the app keeps them. They make "2 agreed
    Friday" and "end call" call commands; with no call open those are "nocall".

    Besides the reply: outcome, agreedBy (ISO, Agreed only) and the checklist line (lineSection, lineRule, lineText)
    for an outcome, which the flow saves; buttons for Teams; storeName, the name of the store answered for."""
    today = today or data.window_start
    who = str(login or "").strip().lower()
    sm = data.logins.get(who, "")
    role = "rep" if sm else data.access.get(who, "")
    listed = tuple(key for key in str(last_candidates or "").split("|") if key)
    visible = data.visible_for(sm) if sm else None
    call_key = str(call_store or "")
    call_open = call_key in data.stores and (visible is None or call_key in visible)
    found = lookup.resolve(text, data.tables, sm, last_store, visible, listed, str(last_section or ""),
                           call_key if call_open else "", today)
    store, section, note = found.store, found.section, ""
    planned = sm in data.planned_reps
    extra = dict.fromkeys(ANSWER_FIELDS[7:], "")
    if not role:
        status = "help" if found.status == "help" else "outsider"
        reply = data.replies[status]
        return {"status": status, "store": "", "section": "", "candidates": "", "reply": reply, "sm": "",
                "build": data.built_at, **extra}

    def named_chain(template: str) -> str:
        return (template.replace("{chain}", lookup.CHAIN_NAMES[found.chain])
                .replace("{place}", lookup.place_name(found.matched)))

    if found.status == "store":
        reply = data.replies[SECTION_KEY.format(key=found.store, section=found.section)]
    elif found.status in ("callstart", "callopen"):
        reply = (call_start_reply(data.replies, data.stores[found.store]) if found.status == "callstart" else
                 call_open_reply(data.replies, data.stores[found.store], call_minutes_text))
        extra["buttons"] = call_buttons(len(data.stores[found.store].get("checklist") or []))
    elif found.status == "outcome":
        item = data.stores[found.store]["checklist"][found.line - 1]
        reply = outcome_reply(data.replies, found.line, item, found.outcome, found.agreed)
        extra.update({"outcome": found.outcome, "agreedBy": found.agreed, "lineSection": item["section"],
                      "lineRule": item["rule"], "lineText": item["text"], "buttons": BUTTON_END})
    elif found.status == "callend":
        reply = call_end_reply(data.replies, data.stores[found.store], call_log, call_minutes_text)
        extra["buttons"] = BUTTON_NEXT
    elif found.status == "none" and found.outcome:
        reply = outcome_range_reply(data.replies, found.line, len(data.stores[call_key].get("checklist") or []))
    elif found.status == "notyours":
        named = data.stores.get(found.store)
        what = f"{named['name']} ({named['key']}) is" if named else "Those stores are"
        reply = data.replies["notyours"].replace("{what}", what)
    elif found.status in ("candidates", "otherchain"):
        numbered = "\n".join(f"{n}. {option_line(data.stores[key])}" for n, key in enumerate(found.candidates, start=1))
        example = f"{found.candidates[0]} {lookup.ASK_PHRASES[found.section]}"
        head = (data.replies["candidates-head"] if found.status == "candidates"
                else named_chain(data.replies["otherchain-head"]))
        reply = "\n\n".join([head, numbered, data.replies["candidates-tip"].replace("{example}", example)])
    elif found.status == "nochain":
        reply = named_chain(data.replies["nochain"])
    elif found.status in ("route", "next", "gaps") and not sm:
        reply = data.replies[f"{found.status}-not-rep"]
    elif found.status in ("route", "next", "gaps") and not planned:
        reply = data.replies[f"{found.status}-no-plan"]
    elif found.status == "route":
        if found.day in ("", "today"):
            days = sorted(day for owner, day in data.routes if owner == sm and day >= today)
            reply = data.routes[(sm, days[0])] if days else data.replies["route-none"]
        else:
            day = lookup.day_date(found.day, date.fromisoformat(today)).isoformat()
            reply = data.routes.get((sm, day)) or data.replies["route-day-none"].replace("{day}", day_label(day))
    elif found.status in lookup.REP_SECTIONS:
        reply = (data.replies.get(REP_KEY.format(status=found.status, sm=sm), "") if sm else "")
        reply = reply or data.replies[f"{found.status}-not-rep"]
    elif found.status == "next":
        picked = lookup.next_call(data.calls.get(sm, []), last_store, today)
        if picked is None:
            reply = data.replies["next-none"]
        else:
            call, number, count = picked
            store, section = call["key"], lookup.DEFAULT_SECTION
            reply = data.replies[SECTION_KEY.format(key=store, section=section)]
            note = (data.replies["next-note"].replace("{day}", day_label(call["date"]))
                    .replace("{number}", str(number)).replace("{count}", str(count)))
    elif found.status == "gaps":
        gaps = {key: len(s.get("kpi_gaps") or []) for key, s in data.stores.items()}
        rows = lookup.gap_calls(data.calls.get(sm, []), gaps, today)
        if not rows:
            reply = data.replies["gaps-none"].replace("{day}", day_label(today))
        else:
            shown = rows[:lookup.MAX_GAP_CALLS]
            lines = [gap_line(n, call, data.stores[call["key"]]) for n, call in enumerate(shown, start=1)]
            if len(rows) > len(shown):
                lines.append(data.replies["gaps-more"].replace("{count}", str(len(rows) - len(shown))))
            head = data.replies["gaps-head"].replace("{count}", plural(len(rows), "store")).replace("{day}", day_label(today))
            reply = "\n\n".join([head, "\n".join(lines), data.replies["route-tip"]])
    else:
        reply = data.replies[found.status]
    if found.status in ("store", "next") and store:
        # A store's reply offers to start a call there; with a call open, to end it (the app hides Start call then too).
        extra["buttons"] = BUTTON_END if call_open else BUTTON_START
    extra["storeName"] = data.stores[store]["name"] if store in data.stores else ""
    reply = with_note(with_note(reply, note), stale_warning(data, today))
    return {"status": found.status, "store": store, "section": section,
            "candidates": "|".join(found.candidates), "reply": reply, "sm": sm, "build": data.built_at, **extra}
