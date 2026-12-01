"""Spoken replies (step 3, 8 Nov 2026; tools/spoken.py): the text each clip says, checked against this week's brief
(data/brief.json) and small fixtures. Every figure said is in the lines the clip was built from (the only other
numbers are counts of what a clip leaves out and of a day's calls, checked exactly); no store code, markdown or emoji
is said; briefs, sections and rep answers stay short; each text rule does what it says; the engine (tts.py in
VOICEAI_TTS_HOME) says every figure left as digits and applies exactly the lexicon entries lexicon_entries_for names;
clip names follow the contract agreed with the app (tools/build_app_data.py); the same brief gives the same clips."""
import copy
import csv
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

import agent_replies as replies
import build_app_data
import spoken
import store_lookup as lookup

NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
MORE_RE = re.compile(r"\b[Aa]nd (\d+) more\b")
CODE_RE = re.compile(r"\b(?:STO|NEW)\d+\b", re.IGNORECASE)
MARKUP_RE = re.compile(r"[*_`#\[\]<>|]|\]\(|https?:|www\.")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
UNSAID_RE = re.compile("[·\u2212+&()/]")      # € and % stay: the engine says them
CONTRACT_RE = re.compile(r"audio-(?P<who>[a-z0-9-]+?)-(?:(?P<key>(?:sto|new)\d+)-(?P<word>[a-z]+)|rep-(?P<answer>[a-z]+)"
                         r"|route-(?P<day>20\d{6}))")
WHAT_RE = re.compile(r"(?:(?P<key>(?:sto|new)\d+)-(?P<word>[a-z]+)|rep-(?P<answer>[a-z]+)|route-(?P<day>20\d{6}))")
TTS_HOME = Path(os.environ.get("VOICEAI_TTS_HOME", r"C:\Users\you\Local\VoiceAI_TTS"))


# ---- this week's brief -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def brief():
    return spoken.load_brief()


@pytest.fixture(scope="module")
def every_clip(brief):
    """Every clip of the brief: every store each rep can open, every section; every rep answer and calls day."""
    return spoken.clip_texts(brief, store_scope="all")


@pytest.fixture(scope="module")
def planned(brief):
    return spoken.clip_texts(brief)


@pytest.fixture(scope="module")
def lexicon():
    return spoken.load_lexicon()


@pytest.fixture(scope="module")
def engine():
    """The TTS engine's tts.py (its normaliser and lexicon are plain Python; Kokoro isn't loaded)."""
    if not (TTS_HOME / "tts.py").is_file():
        pytest.skip(f"no TTS engine at {TTS_HOME}")
    spec = importlib.util.spec_from_file_location("voiceai_tts_engine", TTS_HOME / "tts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module           # its dataclasses look the module up there
    spec.loader.exec_module(module)
    return module


def logins(brief: dict) -> dict[str, str]:
    return {rep["sm"]: rep["login"] for rep in brief["sms"]}


def parse(brief: dict, name: str) -> dict:
    """A clip name's rep and what it is for: {"rep", "key" and "word"} or {"rep", "answer"} or {"rep", "day"}."""
    for rep, login in logins(brief).items():
        prefix = f"audio-{build_app_data.who_of(login)}-"
        if name.startswith(prefix):
            found = WHAT_RE.fullmatch(name[len(prefix):])
            assert found, name
            return {"rep": rep, **{k: v for k, v in found.groupdict().items() if v}}
    raise AssertionError(f"{name} isn't under a rep in the brief")


def stores_by_key(brief: dict) -> dict[str, dict]:
    return {s["key"].lower(): s for s in brief["stores"]}


def openers(brief: dict, store: dict) -> set[str]:
    reps = logins(brief)
    return {rep for rep in (store["sm"], store.get("kpi_rep")) if rep in reps}


# ---- every figure said comes from the lines the clip was built from ---------------------------------------------------
def variants(texts) -> set[str]:
    """Each number in the source as it may be said: in full ("1,031.89"), its euro ("1,031") and cents ("89"), and
    without a ".0" ("20.0" -> "20")."""
    found = set()
    for text in texts:
        for number in NUMBER_RE.findall(str(text or "")):
            whole, _, decimals = number.partition(".")
            found |= {number, whole}
            if decimals:
                found |= {decimals, str(int(decimals))}
    return found


def said(text: str, part: str) -> bool:
    """part is said as a whole item (its first letter in either case): followed by a full stop, comma, semicolon,
    colon, " and " or the end."""
    if not part:
        return False
    return bool(re.search(f"(?i:{re.escape(part[0])})" + re.escape(part[1:]) + r"(?=$|[.,;:]|\s[Aa]nd\s)", text))


def leading_said(text: str, parts: list[str]) -> int:
    """How many of parts, from the first, the text says (a clip reads lines in order and leaves out the rest)."""
    count = 0
    for part in parts:
        if not said(text, part):
            break
        count += 1
    return count


def tile_texts(tile: dict) -> list[str]:
    return [tile["title"], tile["headline"], tile["caption"], *(line["text"] for line in tile["lines"])]


def store_clip_check(store: dict, word: str, text: str) -> tuple[list[str], list[int]]:
    """The source texts of a store clip and the counts it may add ("and 6 more lines": exactly the lines not said)."""
    tiles = {tile["section"]: tile for tile in store["tiles"]}
    if word == "brief":
        return [store["name"], *(t for s in ("Before", "Call", "Priorities") for t in tile_texts(tiles[s]))], []
    tile = tiles[spoken.SECTIONS[word]]
    lines = [spoken.speakable(line["text"]) for line in tile["lines"]]
    shown = leading_said(text, lines)
    more = [len(lines) - shown] if shown < len(lines) else []
    assert [int(n) for n in MORE_RE.findall(text)] == more, (store["key"], word, text)
    if more:
        assert text.endswith(f"And {more[0]} more line{'' if more[0] == 1 else 's'}."), text
    return [store["name"], *tile_texts(tile)], more


def gap_report_check(lines: list[dict], text: str) -> list[int]:
    """The counts a till or core range gap report adds: for each fascia, its stores not named ("and 15 more" = listed
    + the written reply's "+N more" - named); for lost stores, those not named. Checked in order, exactly."""
    expected, lost = [], []
    groups: list[dict] = []
    for line in lines:
        if line["rule"] == "lost":
            lost.append(spoken.speakable(re.sub(r"^Lost:\s*", "", line["text"])))
        elif line["rule"] == "store" and groups:
            groups[-1]["stores"].append(spoken.speakable(line["text"]))
        elif line["rule"] == "more" and groups:
            groups[-1]["more"] += int(re.search(r"\d+", line["text"]).group(0))
        else:
            groups.append({"stores": [], "more": 0})
    body, _, lost_part = text.partition(" Lost: ")
    for group in groups:
        named = leading_said(body, group["stores"])
        assert named <= spoken.GAP_STORES
        rest = len(group["stores"]) - named + group["more"]
        if named and rest:
            expected.append(rest)
    named_lost = leading_said(lost_part, lost)
    if named_lost and named_lost < len(lost):
        expected.append(len(lost) - named_lost)
    assert [int(n) for n in MORE_RE.findall(text)] == expected, text
    return expected


def route_check(brief: dict, rep: str, day: str, text: str) -> tuple[list[str], list[int]]:
    iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    calls = sorted((c for c in brief["route"] if c["sm"] == rep and c["date"] == iso), key=lambda c: c["order"])
    assert calls, (rep, day)
    stores = {s["key"]: s for s in brief["stores"]}
    on = date.fromisoformat(iso)
    assert text.startswith(f"Your calls on {spoken.day_words(iso)}: {len(calls)} call"), text
    numbers = re.findall(r"(?:^|\. )(\d+), ", text)
    assert [int(n) for n in numbers] == [c["order"] for c in calls][:len(numbers)], text
    assert 1 <= len(numbers) <= spoken.ROUTE_CALLS
    rest = len(calls) - len(numbers)
    assert [int(n) for n in MORE_RE.findall(text)] == ([rest] if rest else []), text
    sources = [str(on.day), *(str(c["order"]) for c in calls)]
    for call in calls:
        sources += [stores[call["key"]]["name"], stores[call["key"]]["top_issue"]]
    return sources, [len(calls), *([rest] if rest else [])]


def test_every_figure_said_is_in_the_lines_it_was_built_from(brief, every_clip):
    stores = stores_by_key(brief)
    reps = {rep["sm"]: rep for rep in brief["sms"]}
    checked = Counter()
    for name, text in every_clip.items():
        found = parse(brief, name)
        if "key" in found:
            sources, counts = store_clip_check(stores[found["key"]], found["word"], text)
        elif "answer" in found:
            lines = reps[found["rep"]]["sections"][spoken.REP_ANSWERS[found["answer"]]]
            sources = [line["text"] for line in lines]
            counts = gap_report_check(lines, text) if found["answer"] in ("tillgaps", "coregaps") else []
        else:
            sources, counts = route_check(brief, found["rep"], found["day"], text)
        allowed = variants(sources) | {str(count) for count in counts}
        unknown = [number for number in NUMBER_RE.findall(text) if number not in allowed]
        assert not unknown, (name, unknown, text)
        checked[spoken.clip_kind(name)] += 1
    assert sum(checked.values()) == len(every_clip) > 10_000
    assert set(checked) == {*spoken.ALL_SECTIONS, *(f"rep-{a}" for a in spoken.REP_ANSWERS), "route"}


def test_no_store_code_markup_or_emoji_is_said(every_clip):
    for name, text in every_clip.items():
        for found in (CODE_RE.search(text), MARKUP_RE.search(text), EMOJI_RE.search(text), UNSAID_RE.search(text)):
            assert found is None, (name, found.group(0), text)
        assert "  " not in text and text == text.strip() and text.endswith("."), (name, text)
        assert not re.search(r"[,;:]\s*[,;:.]|\s[,.;:]", text), (name, text)


def test_the_engine_says_every_figure_and_symbol_left(every_clip, engine):
    """Figures stay digits with € and %, for the engine to say: its normaliser leaves no digit or symbol unsaid in any
    clip ("€1,031.89" -> "one thousand and thirty-one euro and eighty-nine cent", "N 17" -> "N seventeen")."""
    for text in set(every_clip.values()):
        said = engine.normalise(text)
        assert not re.search(r"[\d€%\u2212+/&#*_()\[\]]", said), (text, said)
    assert engine.normalise("Order: €1,031.89. Change minus €526, minus 11.2%, 20%. Last visit Tue 20 Oct.") == (
        "Order: one thousand and thirty-one euro and eighty-nine cent. Change minus five hundred and twenty-six euro, "
        "minus eleven point two percent, twenty percent. Last visit Tuesday the twentieth of October.")


def test_the_engine_applies_exactly_the_lexicon_entries_named(planned, lexicon, engine):
    """lexicon_entries_for names exactly the words tts.apply_lexicon respells in the text the engine speaks, so a clip's
    hash changes when, and only when, a pronunciation it uses changes."""
    markers = {word: f"Qx{number}xQ" for number, word in enumerate(sorted(lexicon))}
    used = Counter()
    for text in set(planned.values()):
        applied = engine.apply_lexicon(engine.normalise(text), markers)
        respelt = {word for word, marker in markers.items() if marker in applied}
        named = spoken.lexicon_entries_for(text, lexicon)
        assert set(named) == respelt, (text, sorted(named), sorted(respelt))
        assert named == {word: lexicon[word] for word in sorted(named)}
        used.update(list(named))
    assert used["Bannerc"] > 100 and used["Product B"] > 100 and used["Naas"] >= 1


def test_clips_are_short(every_clip):
    limits = {"brief": spoken.BRIEF_WORDS, "rep": spoken.REP_WORDS, "route": spoken.REP_WORDS}
    for name, text in every_clip.items():
        limit = limits.get(spoken.clip_kind(name).split("-")[0], spoken.SECTION_WORDS)
        assert spoken.word_count(text) <= limit, (name, spoken.word_count(text), text)
    assert spoken.BRIEF_WORDS == 110 and spoken.SECTION_WORDS == 120 and spoken.REP_WORDS == 130


def test_every_store_clip_starts_with_the_store_name(brief, every_clip):
    stores = stores_by_key(brief)
    for name, text in every_clip.items():
        found = parse(brief, name)
        if "key" in found:
            said_name = spoken.speakable(stores[found["key"]]["name"])
            assert text.startswith(said_name + ". "), (name, text)


# ---- clip names: the contract ------------------------------------------------------------------------------------------
def contract_clips(brief: dict) -> set[str]:
    """Every clip the contract allows (as tests/test_app_data.py's every_clip): each store's sections under each rep
    who can open it, each rep's answers, each rep's days with calls."""
    reps = logins(brief)
    clips = {build_app_data.clip_name(reps[rep], f"{s['key'].lower()}-{word}")
             for s in brief["stores"] for rep in {s["sm"], s.get("kpi_rep") or s["sm"]} if rep in reps
             for word in spoken.ALL_SECTIONS}
    clips |= {build_app_data.clip_name(login, f"rep-{answer}") for login in reps.values() for answer in spoken.REP_ANSWERS}
    clips |= {build_app_data.clip_name(reps[c["sm"]], "route-" + c["date"].replace("-", "")) for c in brief["route"]}
    return clips


def test_clip_names_follow_the_contract(brief, every_clip, planned):
    whos = {build_app_data.who_of(login) for login in logins(brief).values()}
    for name in every_clip:
        found = CONTRACT_RE.fullmatch(name)
        assert found and found.group("who") in whos, name
        assert len(name) <= spoken.MAX_CLIP_NAME and build_app_data.servable_clip(name), name
        assert any(name.startswith(f"audio-{who}-") for who in whos)
    assert set(every_clip) == contract_clips(brief)       # "all": every clip the contract allows, nothing else
    assert set(planned) < set(every_clip)
    assert list(every_clip) == sorted(every_clip) and list(planned) == sorted(planned)


def test_the_clip_rules_are_the_apps(brief):
    """The section words, answers, titles and names are the app's and the written replies' (so a spoken reply plays
    for the reply it stands for)."""
    assert list(spoken.SECTIONS) == [word for word, _ in build_app_data.AUDIO_SECTIONS.values()]
    assert list(spoken.SECTIONS.values()) == list(lookup.REPLY_TITLES) == list(build_app_data.AUDIO_SECTIONS)
    assert spoken.REP_ANSWERS == lookup.REP_SECTIONS
    assert spoken.REP_TITLES == {answer: lookup.REPLIES[answer] for answer in lookup.REP_SECTIONS}
    assert spoken.ROUTE_TITLE == lookup.REPLIES["route"] and spoken.REP_EMPTY == replies.REP_EMPTY
    assert (spoken.CLIP_PREFIX, spoken.MAX_CLIP_NAME) == (build_app_data.CLIP_PREFIX, build_app_data.MAX_CLIP_NAME)
    for login in [*logins(brief).values(), " user@example.com "]:
        assert spoken.who_of(login) == build_app_data.who_of(login)
        assert spoken.clip_name(login, "sto2071-brief") == build_app_data.clip_name(login, "sto2071-brief")


def test_a_moved_store_has_its_clips_under_both_reps(brief, planned):
    moved = [s for s in brief["stores"] if s.get("kpi_rep") and s["kpi_rep"] != s["sm"]
             and s["key"] in {c["key"] for c in brief["route"]}]
    assert moved
    reps = logins(brief)
    for store in moved:
        for rep in (store["sm"], store["kpi_rep"]):
            for word in spoken.ALL_SECTIONS:
                name = spoken.clip_name(reps[rep], f"{store['key'].lower()}-{word}")
                assert name in planned, name
        owner = spoken.clip_name(reps[store["sm"]], f"{store['key'].lower()}-kpis")
        assert planned[owner] == planned[spoken.clip_name(reps[store["kpi_rep"]], f"{store['key'].lower()}-kpis")]


def store_keys_under(brief: dict, clips, rep: str) -> set[str]:
    return {found["key"] for found in (parse(brief, name) for name in clips) if found["rep"] == rep and "key" in found}


def test_multiples_reps_get_all_their_stores(brief, planned):
    multiples = [rep for rep in brief["sms"] if not rep["planned"]]
    assert {rep["team"] for rep in multiples} == {"Multiples"} and len(multiples) == 6
    for rep in multiples:
        theirs = {s["key"].lower() for s in brief["stores"] if rep["sm"] in openers(brief, s)}
        assert theirs and store_keys_under(brief, planned, rep["sm"]) == theirs, rep["sm"]
        for key in theirs:
            for word in spoken.ALL_SECTIONS:
                assert spoken.clip_name(rep["login"], f"{key}-{word}") in planned


def test_convenience_reps_get_only_planned_stores(brief, planned, every_clip):
    on_plan = {c["key"].lower() for c in brief["route"]}
    unplanned = {rep["sm"] for rep in brief["sms"] if not rep["planned"]}
    stores = stores_by_key(brief)
    for rep in (r for r in brief["sms"] if r["planned"]):
        mine = store_keys_under(brief, planned, rep["sm"])
        assert all(key in on_plan or openers(brief, stores[key]) & unplanned for key in mine), rep["sm"]
        on_their_plan = {c["key"].lower() for c in brief["route"] if c["sm"] == rep["sm"]}
        assert {key for key in on_their_plan if rep["sm"] in openers(brief, stores[key])} <= mine, rep["sm"]
        assert store_keys_under(brief, every_clip, rep["sm"]) > mine, rep["sm"]   # "all" has their other stores too
    kevin = next(rep for rep in brief["sms"] if rep["sm"] == "Fay Hollis")
    assert kevin["planned"] and not any(c["sm"] == "Fay Hollis" for c in brief["route"])
    assert store_keys_under(brief, planned, "Fay Hollis") <= on_plan        # no plan of his own: nothing of his


def test_calls_clips_only_for_days_with_calls(brief, planned, every_clip):
    reps = logins(brief)
    days = {spoken.clip_name(reps[c["sm"]], "route-" + c["date"].replace("-", "")) for c in brief["route"]}
    for clips in (planned, every_clip):
        assert {name for name in clips if spoken.clip_kind(name) == "route"} == days
    assert len(days) == 40
    multiples = [rep["login"] for rep in brief["sms"] if not rep["planned"]]
    assert not any(name.startswith(spoken.clip_name(login, "route-")) for name in days for login in multiples)


def test_every_rep_has_their_four_answers(brief, planned):
    for rep in brief["sms"]:
        for answer in spoken.REP_ANSWERS:
            assert spoken.clip_name(rep["login"], f"rep-{answer}") in planned


def test_the_same_brief_gives_the_same_clips(brief):
    spoken.speakable.cache_clear()
    first = spoken.clip_records(copy.deepcopy(brief))
    spoken.speakable.cache_clear()
    second = spoken.clip_records(copy.deepcopy(brief))
    assert first == second and list(first) == sorted(first)
    assert json.dumps(first, ensure_ascii=False) == json.dumps(second, ensure_ascii=False)


def test_records_hold_the_text_the_engine_gets(brief, lexicon):
    records = spoken.clip_records(brief)
    for name, record in records.items():
        assert set(record) == {"text", "say", "words"}
        assert record["say"] == record["text"]                   # the engine says the figures and applies the lexicon
        assert record["words"] == len(record["text"].split())
    naas = next(record for record in records.values() if "Banneri Naas" in record["text"])
    assert spoken.lexicon_entries_for(naas["say"], lexicon)["Naas"] == "/nˈAs/"


def test_counts(brief, capsys):
    """Clips by kind, words and minutes of speech at 165 words a minute, for the audio builder's timing."""
    found = {scope: spoken.summary(spoken.clip_records(brief, store_scope=scope)) for scope in spoken.SCOPES}
    with capsys.disabled():
        print()
        for scope, counts in found.items():
            print(f"spoken replies, {scope}: {counts['clips']:,} clips, {counts['words']:,} words, about "
                  f"{counts['minutes']:,} minutes at {spoken.WORDS_PER_MINUTE} words a minute; "
                  + ", ".join(f"{kind} {count:,}" for kind, count in counts["kinds"].items()))
    for counts in found.values():
        assert counts["clips"] == sum(counts["kinds"].values())
        assert counts["minutes"] == round(counts["words"] / 165, 1)
        assert counts["kinds"]["route"] == 40 and counts["kinds"]["rep-scorecard"] == 11
    assert found["planned"]["clips"] < found["all"]["clips"]


# ---- small fixtures: exact texts -------------------------------------------------------------------------------------
TITLES = {"Before": "Before you go in", "Call": "Call sheet", "Priorities": "Priorities", "LastVisit": "Last visit",
          "KPIs": "KPIs at this store", "Talk": "Talking points", "Tills": "Product A at the tills",
          "CoreRange": "Core range", "Sales": "Till sales", "Gaps": "Distribution gaps"}
REPA, REPC, REPB, REPD = ("user@example.com", "user@example.com", "user@example.com",
                                "user@example.com")


def line(text: str, severity: int = 1, rule: str = "x") -> dict:
    return {"text": text, "severity": severity, "rule": rule, "link": ""}


def tile(section: str, headline: str, caption: str = "", lines=()) -> dict:
    return {"section": section, "title": TITLES[section], "headline": headline, "caption": caption, "severity": 1,
            "order": list(TITLES).index(section) + 1,
            "lines": [item if isinstance(item, dict) else line(item) for item in lines]}


def store(key: str, name: str, sm: str, kpi_rep: str = "", in_crm: bool = True, issue: str = "", **tiles) -> dict:
    found = {section: tile(section, "Nothing yet") for section in TITLES}
    found.update(tiles)
    return {"key": key, "name": name, "sm": sm, "kpi_rep": kpi_rep or sm, "in_crm": in_crm, "top_issue": issue,
            "top_issue_severity": 2 if issue else 0, "tiles": list(found.values())}


LEADERBOARD = [
    line("Convenience, October 2026: 1. Eli Rowe 180 · 2. Ada Frost 160 · 2. Gus Penn 160 · 4. "
         "**Cara Quill** 100 · Fay Hollis not ranked", 1, "month"),
    line("Convenience, year to date (from July): 1. Ada Frost 690 · 2. Eli Rowe 650 · 3. Gus Penn 630 · "
         "4. **Cara Quill** 580 · 5. Fay Hollis 491", 1, "ytd"),
    line("Multiples, October 2026: 1. Nia Pryce 80 · 2. Jo Camden 70 · 3. Hana Voss 65", 1, "month"),
]
TILL_STORES = ["Bannerc Balbriggan", "Bannerc Dunshauglin", "Bannerc Finglas", "Bannerc Hansfield",
               "Bannerc Heuston", "Bannerc Killester", "Bannerc Lusk"]
CORE_STORES = ["Artane - McHugh 544: Product B", "Balbriggan - Pelco 2007: Product A 500mg, Product B",
               "Ballygall - Pelco 2002: Product C", "Ballymun - Murphy (C) 990: Toothbrush", "Blanchardstown Pelco: Toothbrush",
               "Cabra - Kenna 252: Product B"]
GAP_LINES = [f"Line {n} paste · €{n}0 a month · New listing" for n in range(1, 12)]


@pytest.fixture
def mini() -> dict:
    """Four reps: Cara and Marcus (Convenience, with calls), Kyle (Convenience, no calls) and Blake (Multiples, no
    dated plan); Bannerc Ardee moved from Marcus's KPI report to Cara's plan; a store not set up in field system."""
    ardee = store(
        "STO2071", "Bannerc Ardee", "Cara Quill", "Gus Penn",
        issue="Product A lost from the tills: there at the end of September, none at the Tue 20 Oct visit",
        Before=tile("Before", "2 things", "Most important first", [
            line("Product A lost from the tills: there at the end of September, none at the Tue 20 Oct visit", 2,
                 "tills-lost"), line("Till sales down 11% on October 2025", 2, "sales")]),
        Call=tile("Call", "Nothing carried over", "From earlier visits and field system", [
            line("Last order Tue 20 Oct, 17 days ago; usually every 22 days", 1, "order"),
            line("Contact: Emma (decision maker, recorded Tue 20 Oct)", 1, "contact")]),
        Priorities=tile("Priorities", "1 to fix", "Top action", [line("Get Product A back at the tills", 2, "tills")]),
        KPIs=tile("KPIs", "0 of 2 on track", "Product A at the tills · Sales growth", [
            line("Product A at the tills here: no · Cara Quill: 20.0%, October target 28.2%", 2, "kpi-tills"),
            line("Sales growth here: −11.2% · Cara Quill: −4.6%, target −3.1%", 2, "kpi-sales")]),
        Sales=tile("Sales", "€4,150", "October till sales · −11.2% on October 2025", [
            line("October 2025: €4,676 · change −€526", 1, "sales-sply"),
            line("22nd of Gus Penn's 26 Bannerc stores on growth", 1, "sales-rank")]),
        LastVisit=tile("LastVisit", "Tue 20 Oct", "2 weeks ago · Gus Penn", [
            line("Order: €1,031.89 via BANNERC", 0, "order")]),
        Gaps=tile("Gaps", "Nothing out", "All 6 expected lines held in September 2026"))
    dunleer = store(
        "STO100", "Bannerd Dunleer (Main St)", "Cara Quill",
        Before=tile("Before", "3 things", "Most important first", [
            line("Product A not at the tills at the latest check", 2, "tills"),
            line("Core range out: Product B and Product C", 2, "core:Product B+Product C"),
            line("Get it back: Product B paste, €73 a month", 2, "gap")]),
        Call=tile("Call", "1 to check", "From earlier visits and field system", [
            line("Order due: the last order was Wed 15 Apr, 205 days ago; this store usually orders every 40 days", 2,
                 "order-due"), line("Contact: Joe (store contact, recorded Thu 5 Nov)", 1, "contact")]),
        Priorities=tile("Priorities", "4 to fix", "Top 3 actions, most important first", [
            line("Get Product A at the tills", 2, "tills"), line("Get Product B on the shelf (core range)", 2, "core"),
            line("New listing: Product C paste (€57 a month)", 2, "gap")]),
        Gaps=tile("Gaps", "11 lines out", "€660 a month at stake · September 2026",
                  [line(text, 2, "gap") for text in GAP_LINES]))
    naas = store("STO200", "Bannerj Naas", "Cara Quill",
                 Priorities=tile("Priorities", "Nothing to fix", "All clear: Product A at the tills and distribution"),
                 Before=tile("Before", "All clear", "Nothing flagged at this store"))
    cobh = store("STO300", "Banneri Cobh", "Hana Voss")
    pallaskenry = store("NEW40", "Bannerd Pallaskenry", "Gus Penn", in_crm=False,
                        Before=tile("Before", "1 thing", "Most important first", [
                            line("Not set up in field system yet: no visits, orders or KPI checks on file", 1, "crm")]))
    graham_sections = {
        "Scorecard": [
            line("October 2026: 100 points, 4th in Convenience (targets hit 60 · beating them 20 · growth 20)", 0, "rank"),
            line("Volume: 2 of 4 targets hit", 1, "group"), line("Product A at the tills: 3 of 3 targets hit", 0, "group"),
            line("Core range: Product B · BANNERB: 39.6% · target 50.0% · not hit", 2, "kpi")],
        "Leaderboard": LEADERBOARD,
        "TillGaps": [line("Bannerc: 9 stores without Product A at the tills", 2, "count"),
                     *(line(name, 2, "store") for name in TILL_STORES), line("+2 more", 1, "more"),
                     line("Bannerd: none", 0, "count"),
                     line("Lost: Bannerc Balbriggan (Thu 15 Oct)", 2, "lost"),
                     line("Lost: Bannerj Brookfield (Quill St) (Tue 6 Oct)", 2, "lost")],
        "CoreGaps": [line("Bannerd: 7 stores with a core range line out", 2, "count"),
                     *(line(text, 2, "store") for text in CORE_STORES), line("+1 more", 1, "more")]}
    return {
        "build": {"Built At": "2026-11-08T09:20:11"},
        "sms": [{"sm": "Cara Quill", "login": REPA, "team": "Convenience", "planned": True,
                 "sections": graham_sections},
                {"sm": "Gus Penn", "login": REPC, "team": "Convenience", "planned": True, "sections": {}},
                {"sm": "Fay Hollis", "login": REPB, "team": "Convenience", "planned": True, "sections": {}},
                {"sm": "Hana Voss", "login": REPD, "team": "Multiples", "planned": False,
                 "sections": {"Leaderboard": LEADERBOARD}}],
        "stores": [ardee, dunleer, naas, cobh, pallaskenry],
        "route": [{"key": "STO2071", "date": "2026-11-09", "sm": "Cara Quill", "order": 1},
                  {"key": "STO100", "date": "2026-11-09", "sm": "Cara Quill", "order": 2},
                  {"key": "NEW40", "date": "2026-11-10", "sm": "Gus Penn", "order": 1}]}


def names_for(login: str, key: str) -> set[str]:
    return {spoken.clip_name(login, f"{key}-{word}") for word in spoken.ALL_SECTIONS}


def test_fixture_clip_names(mini):
    answers = {spoken.clip_name(login, f"rep-{answer}") for login in (REPA, REPC, REPB, REPD)
               for answer in spoken.REP_ANSWERS}
    days = {spoken.clip_name(REPA, "route-20261109"), spoken.clip_name(REPC, "route-20261110")}
    planned = (names_for(REPA, "sto2071") | names_for(REPC, "sto2071") | names_for(REPA, "sto100")
               | names_for(REPD, "sto300") | names_for(REPC, "new40"))
    assert set(spoken.clip_texts(mini)) == planned | answers | days
    # "all" adds Bannerj Naas: Cara's, but not on his plan.
    assert set(spoken.clip_texts(mini, store_scope="all")) == planned | answers | days | names_for(REPA, "sto200")
    assert "audio-cara-quill-example-com-sto2071-brief" in planned
    assert set(spoken.clip_texts(mini, sections=["brief", "Gaps"])) == (
        {name for name in planned if name.endswith(("-brief", "-gaps"))} | answers | days)
    with pytest.raises(ValueError):
        spoken.clip_texts(mini, store_scope="everything")
    with pytest.raises(ValueError):
        spoken.clip_texts(mini, sections=["podcast"])


def test_a_section_says_the_store_title_headline_caption_and_lines(mini):
    ardee, dunleer = mini["stores"][0], mini["stores"][1]
    assert spoken.section_text(ardee, "gaps") == (
        "Bannerc Ardee. Distribution gaps: nothing out. All 6 expected lines held in September 2026.")
    assert spoken.section_text(ardee, "Gaps") == spoken.section_text(ardee, "gaps")
    assert spoken.section_text(ardee, "kpis") == (
        "Bannerc Ardee. KPIs at this store: 0 of 2 on track. Product A at the tills here: no. Cara Quill: 20%, "
        "October target 28.2%. Sales growth here: minus 11.2%. Cara Quill: minus 4.6%, target minus 3.1%.")
    assert spoken.section_text(ardee, "sales") == (
        "Bannerc Ardee. Till sales: €4,150. October till sales, minus 11.2% on October 2025. October 2025: €4,676, "
        "change minus €526. 22nd of Gus Penn's 26 Bannerc stores on growth.")
    assert spoken.section_text(ardee, "lastvisit") == (
        "Bannerc Ardee. Last visit: Tue 20 Oct. 2 weeks ago, Gus Penn. Order: €1,031.89 via Bannerc.")
    assert spoken.section_text(ardee, "call") == (   # the caption only says where the lines come from
        "Bannerc Ardee. Call sheet: nothing carried over. Last order Tue 20 Oct, 17 days ago; usually every 22 days. "
        "Contact: Emma, decision maker, recorded Tue 20 Oct.")
    gaps = spoken.section_text(dunleer, "gaps")
    assert gaps == ("Bannerd Dunleer, Main Street. Distribution gaps: 11 lines out. €660 a month at stake, September "
                    "2026. Line 1 paste, €10 a month, new listing. Line 2 paste, €20 a month, new listing. Line 3 paste, "
                    "€30 a month, new listing. Line 4 paste, €40 a month, new listing. Line 5 paste, €50 a month, new "
                    "listing. And 6 more lines.")
    assert spoken.section_text(store("STO1", "X", "Cara Quill"), "corerange") == "X. Core range: nothing yet."


def test_a_section_with_long_lines_says_fewer(mini):
    long = [f"Line {n} " + "word " * 28 for n in range(1, 6)]
    found = store("STO9", "Bannerd Test", "Cara Quill", Talk=tile("Talk", "5 points", lines=long))
    text = spoken.section_text(found, "talk")
    assert spoken.word_count(text) <= spoken.SECTION_WORDS
    shown = sum(f"Line {n} word" in text for n in range(1, 6))
    assert shown == 3 and text.endswith("And 2 more lines.")


def test_the_brief(mini):
    ardee, dunleer, naas, _, pallaskenry = mini["stores"]
    assert spoken.brief_text(ardee) == (
        "Bannerc Ardee. Before you go in: 2 things. Product A lost from the tills: there at the end of September, none "
        "at the Tue 20 Oct visit. Till sales down 11% on October 2025. Top action: get Product A back at the tills.")
    assert spoken.section_text(ardee, "brief") == spoken.brief_text(ardee)
    assert spoken.brief_text(dunleer) == (
        "Bannerd Dunleer, Main Street. Before you go in: 3 things. Product A not at the tills at the latest check. Core "
        "range out: Product B and Product C. Get it back: Product B paste, €73 a month. Call sheet: order due: the last "
        "order was Wed 15 Apr, 205 days ago; this store usually orders every 40 days. Top actions: first, get Product A "
        "at the tills. Second, get Product B on the shelf, core range. Third, new listing: Product C paste, €57 a "
        "month.")
    assert spoken.brief_text(naas) == (
        "Bannerj Naas. Before you go in: all clear. Priorities: nothing to fix. All clear: Product A at the tills and "
        "distribution.")
    assert spoken.brief_text(pallaskenry) == (
        "Bannerd Pallaskenry. Not set up in field system yet: no visits, orders or KPI checks on file.")


def test_a_long_brief_drops_the_call_sheet_first_then_later_before_lines():
    def long_store(before_words: int) -> dict:
        befores = [line(f"Point {n} " + "word " * (before_words - 2), 2) for n in range(1, 4)]
        checks = [line(f"Check {n} " + "word " * 18, 2) for n in range(1, 4)]
        return store("STO9", "Bannerd Test", "Cara Quill",
                     Before=tile("Before", "3 things", "Most important first", befores),
                     Call=tile("Call", "3 to check", "", checks),
                     Priorities=tile("Priorities", "1 to fix", "Top action", [line("Get Product A at the tills", 2)]))
    fits = spoken.brief_text(long_store(20))      # 2 + 6 + 60 + 7 words: fits without the call sheet
    assert "Call sheet" not in fits and all(f"Point {n} word" in fits for n in (1, 2, 3))
    assert fits.endswith("Top action: get Product A at the tills.") and spoken.word_count(fits) <= 110
    trimmed = spoken.brief_text(long_store(40))   # the third Before line goes too
    assert "Call sheet" not in trimmed and "Point 2 word" in trimmed and "Point 3" not in trimmed
    assert trimmed.endswith("Top action: get Product A at the tills.") and spoken.word_count(trimmed) <= 110
    short = spoken.brief_text(long_store(5))
    assert "Call sheet: Check 1 word" in short and "Check 3 word" in short and spoken.word_count(short) <= 110


def test_rep_answers(mini):
    cara = mini["sms"][0]
    assert spoken.rep_text(cara, "scorecard") == (
        "Your KPIs. October 2026: 100 points, 4th in Convenience, targets hit 60, beating them 20, growth 20. Volume: 2 "
        "of 4 targets hit. Product A at the tills: 3 of 3 targets hit.")
    assert spoken.rep_text(cara, "leaderboard") == (
        "League table. Convenience, October 2026: First, Eli Rowe, 180 points. Joint second, Ada Frost and "
        "Gus Penn, 160. Fourth, Cara Quill, 100. Fay Hollis not ranked. Convenience, year to date, from "
        "July: First, Ada Frost, 690 points. Second, Eli Rowe, 650. Third, Gus Penn, 630. Fourth, Cara "
        "Quill, 580. Fifth, Fay Hollis, 491.")
    assert spoken.rep_text(mini["sms"][3], "leaderboard") == (   # Blake hears the Multiples table only
        "League table. Multiples, October 2026: First, Nia Pryce, 80 points. Second, Jo Camden, 70. Third, Blake "
        "Tully, 65.")
    assert spoken.rep_text(cara, "tillgaps") == (
        "Your stores without Product A at the tills. Bannerc: 9 stores without Product A at the tills. Bannerc "
        "Balbriggan, Bannerc Dunshauglin, Bannerc Finglas, Bannerc Hansfield, Bannerc Heuston, and 4 more. "
        "Bannerd: none. Lost: Bannerc Balbriggan, Thu 15 Oct; Bannerj Brookfield, Quill Street, Tue 6 Oct.")
    assert spoken.rep_text(cara, "coregaps") == (
        "Your core range gap stores. Bannerd: 7 stores with a core range line out. Artane, McHugh 544: Product B. "
        "Balbriggan, Pelco 2007: Product A 500 milligrams, Product B. Ballygall, Pelco 2002: Product C. Ballymun, "
        "Murphy, C, 990: Toothbrush. Blanchardstown Pelco: Toothbrush. And 2 more.")
    assert spoken.rep_text(mini["sms"][1], "scorecard") == "Your KPIs. No figures for you in this build."
    with pytest.raises(ValueError):
        spoken.rep_text(cara, "podcast")


def test_a_long_gap_report_names_fewer_stores_and_keeps_the_counts():
    names = [f"Bannerc Store Number {n} Longer Name" for n in range(1, 11)]
    lines = []
    for fascia in ("Bannerc", "Bannerd", "BANNERB", "Generics"):
        lines += [line(f"{fascia}: 30 stores without Product A at the tills", 2, "count"),
                  *(line(name, 2, "store") for name in names), line("+20 more", 1, "more")]
    text = spoken.rep_text({"sm": "X", "team": "Convenience", "sections": {"TillGaps": lines}}, "tillgaps")
    assert spoken.word_count(text) <= spoken.REP_WORDS
    named = len(re.findall(r"Store Number \d+ Longer Name", text)) // 4
    assert 1 <= named < 5 and text.count(f"and {30 - named} more") == 4
    assert text.count("30 stores without Product A at the tills") == 4


def test_calls_for_a_day(mini):
    stores = {s["key"]: s for s in mini["stores"]}
    assert spoken.route_text(mini["route"][:2], stores, "2026-11-09") == (
        "Your calls on Monday 9 November: 2 calls. 1, Bannerc Ardee: Product A lost from the tills: there at the end of "
        "September, none at the Tue 20 Oct visit. 2, Bannerd Dunleer, Main Street.")
    many = [{"key": f"STO{n}", "date": "2026-11-12", "sm": "Cara Quill", "order": n} for n in range(1, 11)]
    named = {f"STO{n}": store(f"STO{n}", f"Bannerd Town {n}", "Cara Quill",
                              issue="Product A not at the tills at the latest check") for n in range(1, 11)}
    text = spoken.route_text(list(reversed(many)), named, "2026-11-12")
    assert text.startswith("Your calls on Thursday 12 November: 10 calls. 1, Bannerd Town 1: Product A not at the tills")
    assert "8, Bannerd Town 8:" in text and "9, Bannerd" not in text and text.endswith("And 2 more.")
    one = spoken.route_text(many[:1], named, "2026-11-12")
    assert one.startswith("Your calls on Thursday 12 November: 1 call. 1, Bannerd Town 1")
    assert spoken.clip_texts(mini)[spoken.clip_name(REPA, "route-20261109")] == spoken.route_text(
        mini["route"][:2], stores, "2026-11-09")


def test_a_moved_stores_text_is_the_same_under_both_reps(mini):
    clips = spoken.clip_texts(mini)
    for word in spoken.ALL_SECTIONS:
        assert clips[spoken.clip_name(REPA, f"sto2071-{word}")] == clips[spoken.clip_name(REPC, f"sto2071-{word}")]


def test_the_command_line(mini, tmp_path, capsys):
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(mini), encoding="utf-8")
    out = tmp_path / "records.json"
    name = spoken.clip_name(REPA, "sto2071-gaps")
    unplanned = spoken.clip_name(REPA, "sto200-brief")         # Bannerj Naas: only in "all", still shown
    assert spoken.main(["--brief", str(path), "--show", name, unplanned, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "planned: 73 clips" in printed and "all: 84 clips" in printed and "minutes of speech" in printed
    assert "text: Bannerc Ardee. Distribution gaps: nothing out." in printed
    assert "lexicon: Ardee = /ɑːdˈiː/, Bannerc = Birche" in printed
    assert "text: Bannerj Naas. Before you go in: all clear." in printed and "lexicon: Naas = /nˈAs/" in printed
    assert "no such clip" not in printed
    assert json.loads(out.read_text(encoding="utf-8")) == spoken.clip_records(mini)


# ---- the text rules ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, said", [
    # figures stay digits, with € and % (the engine says them); signs become words; ".0" goes (else "point zero")
    ("€4,150", "€4,150"), ("€1,031.89", "€1,031.89"), ("−€526", "minus €526"), ("+€962", "plus €962"),
    ("Order: €302.64 via BANNERD", "Order: €302.64 via Bannerd"), ("€0 a month", "€0 a month"), ("€5.00", "€5"),
    ("October 2025: €4,676 · change −€526", "October 2025: €4,676, change minus €526"),
    ("28.2%", "28.2%"), ("20.0%", "20%"), ("100.0%", "100%"), ("−11.2%", "minus 11.2%"), ("+1.5%", "plus 1.5%"),
    ("+42.0%", "plus 42%"), ("−0.3%", "minus 0.3%"), ("2.05", "2.05"),
    ("Volume · BANNERB: 278 of 138 cases (201.4%)", "Volume. BANNERB: 278 of 138 cases, 201.4%"),
    # dates stay as written: the engine says "Tue 20 Oct" as "Tuesday the twentieth of October"
    ("Tue 20 Oct", "Tue 20 Oct"), ("no visits since 6 Sep 2026", "no visits since 6 Sep 2026"),
    ("w/c 9 Nov", "week commencing 9 Nov"), ("W/C Mon 9 Nov", "week commencing Mon 9 Nov"),
    ("1st, 2nd, 3rd and 22nd", "1st, 2nd, 3rd and 22nd"), ("6th of your 43 Bannerd stores", "6th of your 43 Bannerd stores"),
    # store codes, markdown, emoji and links
    ("Bannerc Ardee (STO2071)", "Bannerc Ardee"), ("NEW40 Bannerd Pallaskenry", "Bannerd Pallaskenry"),
    ("STO0000002071 core range", "core range"), ("4. **Cara Quill** 100", "4. Cara Quill 100"),
    ("_From the KPI report_", "From the KPI report"), ("🔴 Product A not at the tills", "Product A not at the tills"),
    ("⚠️ This brief ran out on Thu 19 Nov", "This brief ran out on Thu 19 Nov"),
    ("Out: Product B · [Photo](https://example.com/p.jpg)", "Out: Product B"),
    # "·": a sentence break before its own "label: value", otherwise a comma
    ("Product A at the tills here: no · you: 20.0%, October target 28.2%",
     "Product A at the tills here: no. You: 20%, October target 28.2%"),
    ("Product C paste · €38 a month · New listing", "Product C paste, €38 a month, new listing"),
    ("2 weeks ago · Gus Penn", "2 weeks ago, Gus Penn"),
    ("October 2026: 100 points, 4th in Convenience (targets hit 60 · beating them 20 · growth 20)",
     "October 2026: 100 points, 4th in Convenience, targets hit 60, beating them 20, growth 20"),
    # brackets, dashes and slashes
    ("Get Product A at 4 more tills (4 of 8 now)", "Get Product A at 4 more tills, 4 of 8 now"),
    ("Off-fixture displays at the last check (Thu 22 Oct): Oral Care yes",
     "Off-fixture displays at the last check, Thu 22 Oct: Oral Care yes"),
    ("Lost: Bannerj Brookfield (Quill St) (Tue 6 Oct)", "Lost: Bannerj Brookfield, Quill Street, Tue 6 Oct"),
    ("Bannerc Ashgrove - Fenwick", "Bannerc Ashgrove, Fenwick"), ("Bannerd/bannerq Millbrook", "Bannerd bannerq Millbrook"),
    ("Bannerd Dublin 2 41/42 Harbour Street", "Bannerd Dublin 2 41 42 Harbour Street"),
    # abbreviations
    ("POG compliant", "planogram compliant"), ("Banneri MSL", "Banneri M S L"), ("No EPOS", "No till sales"),
    ("1 SKU, 3 SKUs", "1 line, 3 lines"), ("Product G & H", "Product G and H"), ("A&B", "A and B"),
    ("From October till sales (product EPOS)", "From October till sales"),
    # units, letters run into digits, number ranges
    ("Product A 500mg", "Product A 500 milligrams"), ("Toothpaste 75ml", "Toothpaste 75 millilitres"),
    ("1ml", "1 millilitre"), ("Product F Senior 50+", "Product F Senior 50 plus"),
    ("Bannerj N99 Plaza Glenvale", "Bannerj N 99 Plaza Glenvale"), ("Bannerj Millbrook (Q7 Group)", "Bannerj Millbrook, Q 7 Group"),
    ("Q4 Services", "Q 4 Services"), ("Bannerk Harbour Station Dublin8", "Bannerk Harbour Station Dublin 8"),
    ("Bannerd Dublin 7 4 - 6 North Quill Street", "Bannerd Dublin 7 4-6 North Quill Street"),
    ("Bannerj 8To12 Ashby Quay Dublin8", "Bannerj 8-12 Ashby Quay Dublin 8"), ("Cornershop8-12 Ashgrove", "Cornershop 8-12 Ashgrove"),
    ("Bannerg 8To12brookfield Meath", "Bannerg 8-12 brookfield Meath"),
    # street words and names
    ("Bannerj Glenvale (Harbour Rd)", "Bannerj Glenvale, Harbour Road"), ("Bannerg Quill St", "Bannerg Quill Street"),
    ("Banneri Ashby St Brookfield", "Banneri Ashby Street Brookfield"),
    ("Bannerg St Fenwicks Centre", "Bannerg Saint Fenwicks Centre"),
    ("Bannerj Express Millbrook (St Mary's Rd)", "Bannerj Express Millbrook, Saint Mary's Road"),
    ("Bannerj Quill St Lr (No 72-Deli)", "Bannerj Quill Street Lower, Number 72-Deli"),
    ("Bannerj Ashby St (No 41)", "Bannerj Ashby Street, Number 41"), ("Bannerd Fenwick Ave", "Bannerd Fenwick Avenue"),
    ("Bannerl Brookfield Rd. Glenvale", "Bannerl Brookfield Road Glenvale"),
    ("Bannern Ashgrove Sc", "Bannern Ashgrove Shopping Centre"), ("Bannerk Quill Ss Millbrook", "Bannerk Quill Service Station Millbrook"),
    ("Bannerj Express Glenvale Co Clare", "Bannerj Express Glenvale County Clare"),
    ("Bannerd Brookfield T/a Ashby Supermarket", "Bannerd Brookfield trading as Ashby Supermarket"),
    ("Order: €1,247.33 via BANNERC", "Order: €1,247.33 via Bannerc"), ("via BANNERI", "via Banneri"),
    ("BANNERB, KPI and Bannerq", "BANNERB, KPI and Bannerq"),
    # nothing to change
    ("Core range: every scored line is in here", "Core range: every scored line is in here"), ("", ""),
])
def test_speakable(text, said):
    assert spoken.speakable(text) == said


def test_speakable_keeps_every_figure_as_digits():
    text = "Client till sales here were €4,150 in October, down 11.2% on October 2025 (€4,676)"
    assert spoken.speakable(text) == ("Client till sales here were €4,150 in October, down 11.2% on October 2025, "
                                      "€4,676")
    assert NUMBER_RE.findall(spoken.speakable(text)) == ["4,150", "11.2", "2025", "4,676"]


def test_lower_first_only_lowers_common_words():
    assert spoken.lower_first("Nothing out") == "nothing out"
    assert spoken.lower_first("Get it back: Product B paste") == "get it back: Product B paste"
    assert spoken.lower_first("Product A lost") == "Product A lost" and spoken.lower_first("Tue 20 Oct") == "Tue 20 Oct"
    assert spoken.lower_first("€4,150") == "€4,150" and spoken.lower_first("") == ""


def test_captions_are_said_only_when_they_add_a_fact():
    assert not spoken.caption_adds_a_fact(tile("Before", "2 things", "Most important first"))
    assert not spoken.caption_adds_a_fact(tile("Priorities", "4 to fix", "Top 3 actions, most important first"))
    assert not spoken.caption_adds_a_fact(tile("KPIs", "0 of 2", "Product A at the tills · Sales growth", ["a"]))
    assert spoken.caption_adds_a_fact(tile("KPIs", "Nothing measured", "No KPI reading for this store yet"))
    assert spoken.caption_adds_a_fact(tile("Gaps", "Nothing out", "All 6 expected lines held in September 2026"))
    assert spoken.caption_adds_a_fact(tile("LastVisit", "Tue 20 Oct", "2 weeks ago · Gus Penn"))


# ---- the pronunciation list (config/pronunciations.csv), applied by the engine ----------------------------------------
ASKED = ("Youghal", "Naas", "Cobh", "Dun Laoghaire", "Portlaoise", "Abbeyleix", "Drogheda", "Athy", "Carrick-on-Shannon",
         "Clonmel", "Kilkenny", "Leixlip", "Ballinasloe", "Product E", "Product B", "Product C")
OWN = {"Abbeyleix": "Abbey Leeks", "Athy": "A-thigh", "Carrick-on-Shannon": "Carrick on Shannon", "Kilkenny": "Kil-kenny",
       "Leixlip": "Leeks-lip", "Product E": "Cor-so-dill", "Product B": "Aqua-fresh", "Product C": "Senso-dine"}
# Added after the list was seeded: "VoiceAI" is one word, so the Client entry never reached it (found 8 Nov 2026).
ADDED = {"VoiceAI": "/hˈAliɒn ˌAˈI/"}
CHECKED = "checked by speech recognition, 8 Nov 2026"
FIRST_NAMES = {"Client", "Niamh", "Padraig", "Ciaran", "Eoin", "Roisin", "Grainne", "Cathal", "Mairead", "Fionnuala",
               "Tadhg"}


def test_the_pronunciation_list(lexicon):
    """The one list: the engine's checked entries (phonemes copied exactly), and respellings for the words asked for
    that weren't in it; every row has a note, and every row in phonemes has a spelling for voices that read text."""
    with open(spoken.LEXICON, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["Word", "Say", "Spelt", "Note"] and len(rows) == len(lexicon) == 38
    assert all(row["Spelt"].strip() for row in rows if row["Say"].startswith("/"))
    notes = {row["Word"]: row["Note"] for row in rows}
    assert all(note.strip() for note in notes.values())
    assert set(ASKED) <= set(lexicon) and OWN.items() <= lexicon.items() and ADDED.items() <= lexicon.items()
    assert all(say.endswith("/") and len(say) > 2 for say in lexicon.values() if say.startswith("/"))
    assert lexicon["Youghal"] == "/jˈɔːl/" and lexicon["Bannerc"] == "Birche"
    seeded = {word for word, note in notes.items() if note in (CHECKED, "to confirm with someone Irish")}
    assert seeded == set(lexicon) - set(OWN) - set(ADDED) and {w for w in seeded if notes[w] != CHECKED} == FIRST_NAMES
    engine_list = TTS_HOME / "lexicon_ie.json"
    if engine_list.is_file():   # seeded from the engine's list: none left out, the checked values as checked
        entries = json.loads(engine_list.read_text(encoding="utf-8-sig"))["entries"]
        entries = {word: say for word, say in entries.items() if not word.startswith("_")}
        assert set(entries) <= set(lexicon), set(entries) - set(lexicon)
        assert all(lexicon[word] == entries[word] for word in seeded if word in entries)


def test_lexicon_entries_for_finds_whole_words_in_any_case(lexicon):
    assert spoken.lexicon_entries_for("Banneri Naas", lexicon) == {"Naas": "/nˈAs/"}
    assert spoken.lexicon_entries_for("Naasville and Clonmellon", lexicon) == {}
    assert list(spoken.lexicon_entries_for("NAAS road, naas, Kilkenny's Youghal-Cobh road", lexicon)) == [
        "Cobh", "Kilkenny", "Naas", "Youghal"]
    assert spoken.lexicon_entries_for("Bannerd Dún  Laoghaire", lexicon) == {"Dun Laoghaire": "/dʌn lˈɪəɹi/"}
    assert spoken.lexicon_entries_for("Bannerj Express Carrick-On-Shannon, Ashby Fuels", lexicon) == {
        "Carrick-on-Shannon": "Carrick on Shannon"}
    tiny = {"Dun": "Dunn", "Dun Laoghaire": "Dun Leary"}
    assert spoken.lexicon_entries_for("Dun Laoghaire", tiny) == {"Dun Laoghaire": "Dun Leary"}   # longest first, once
    assert spoken.lexicon_entries_for("Dun Laoghaire and Dun", tiny) == tiny
    assert spoken.lexicon_entries_for("Naas", {}) == {} and spoken.lexicon_entries_for("Naas", None) == {}


def test_load_lexicon_refuses_a_word_listed_twice(tmp_path):
    path = tmp_path / "pronunciations.csv"
    path.write_text("Word,Say,Note\nNaas,Nace,a\nNAAS,Nays,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already listed"):
        spoken.load_lexicon(path)
    path.write_text("Word,Say,Note\nDún Laoghaire,/x/,a\nDun Laoghaire,/y/,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already listed"):
        spoken.load_lexicon(path)
    path.write_text("Word,Say,Note\nNaas,,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="both Word and Say"):
        spoken.load_lexicon(path)
    path.write_text("\ufeffWord,Say,Note\nDun  Laoghaire , /dʌn lˈɪəɹi/ ,x\n,,\n", encoding="utf-8")
    assert spoken.load_lexicon(path) == {"Dun Laoghaire": "/dʌn lˈɪəɹi/"}


def test_voices_that_read_text_get_the_spellings():
    spellings = spoken.load_spellings()
    assert spellings["Youghal"] == "Yawl" and spellings["Bannerc"] == "Birche"
    assert spellings["VoiceAI"] == "Hay-lee-on A I" and "Client" in spellings
    assert spoken.respell("I'm at Bannerd Youghal, then Bannerc Naas.", spellings) == (
        "I'm at Bannerd Yawl, then Birche Nace.")
    assert spoken.respell("Bannerd Dún  Laoghaire and Naasville", spellings) == "Bannerd Dun Leery and Naasville"
    assert spoken.respell("This is VoiceAI Daily. Client's", spellings) == "This is Hay-lee-on A I Daily. Hay-lee-on's"
    assert spoken.respell("Nothing to change here.", spellings) == "Nothing to change here."
    assert spoken.respell("Naas", {}) == "Naas" and spoken.respell("Naas", None) == "Naas"


def test_the_figures_said_are_read_as_digits():
    assert spoken.figures("Get it back: Product A 500 milligrams, €42 a month.") == ["500", "42"]
    assert spoken.figures("€1,909 a month; up 0.4% on October 2025") == ["1909", "0.4", "2025"]
    assert spoken.figures("No figures here.") == []


@pytest.mark.parametrize("said, heard, missed", [
    ("Till sales there are up 0.4% on October 2025.", "Till sales, there are up 0.4% on October 2025.", []),
    ("Till sales there are up 0.4% on October 2025.", "Till sales, there are up Doi 4 per fence on October 2025.",
     ["0.4"]),
    ("At 8 of them, the first thing to fix", "At eight of them, the first thing to fix", []),
    ("€28 a month", "twenty-eight euros a month", []),
    ("You've 11 calls today", "You've eleven calls today", []),
    ("€1,909 a month", "1909 euros a month", []),
    ("€87 a month at stake", "€78 a month at stake", ["87"]),
])
def test_a_figure_not_heard_back_is_caught(said, heard, missed):
    assert spoken.figures_missed(said, heard) == missed


def takes(heard_by_take):
    """make and hear for clearest_take: take n's audio is b"n", heard as heard_by_take[n]; the takes made, in order."""
    made = []

    def make(attempt):
        made.append(attempt)
        return str(attempt).encode()

    return make, lambda audio: heard_by_take[int(audio)], made


def test_a_take_with_every_figure_heard_is_kept_and_no_more_are_made():
    make, hear, made = takes(["up 0.4% on October 2025"])
    assert spoken.clearest_take("up 0.4% on October 2025.", make, hear) == (0, [], b"0", 1)
    assert made == [0]


def test_a_garbled_figure_is_said_again_until_it_is_heard():
    make, hear, made = takes(["up Doi 4 per fence on October 2025", "up 0.4 on October 2025", "unused"])
    assert spoken.clearest_take("up 0.4% on October 2025.", make, hear) == (1, [], b"1", 2)
    assert made == [0, 1]


def test_after_the_last_try_the_take_with_fewest_figures_missed_is_kept_the_earlier_on_a_tie():
    said = "€87 a month, up 0.4% on October 2025."
    make, hear, made = takes(["€78 a month, up 0.4% on October 2025", "€78 a month, up Doi 4 on October 2025",
                              "€78 a month, up 0.4% on October 2025", "€78 a month, up Doi 4 on October 2025"])
    assert spoken.clearest_take(said, make, hear, tries=4) == (0, ["87"], b"0", 4)
    assert made == [0, 1, 2, 3]
    make, hear, made = takes(["a month", "€87 a month, up Doi 4", "€87 a month, up 0.4% on October 2025"])
    assert spoken.clearest_take(said, make, hear, tries=2) == (1, ["0.4", "2025"], b"1", 2)
