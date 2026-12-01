"""Call commands (step 2 design, part D, 7 Nov 2026): the grammar and dates in tools/store_lookup.py and the replies and
buttons in tools/agent_replies.py. The Office Script and the app are held to the same answers by tests/test_agent_kit.py
and the golden set."""
import csv
from datetime import date
from pathlib import Path

import pytest

import agent_replies as replies
import rep_brief_logic as logic
import store_lookup as lookup

CONFIG = Path(__file__).resolve().parents[1] / "config"
FRIDAY, MONDAY = date(2026, 11, 6), date(2026, 11, 9)
REP_A, REP_B = "Rep A", "Rep B"
# key: (name, badge, rep, route sort, checklist lines, planned visits)
STORES = {
    "STO1619": ("Bannerc Lusk", "Bannerc", REP_A, 20261109001, 3, ("2026-11-06", "2026-11-16")),
    "STO5486": ("Bannerd Lusk", "Bannerd", REP_A, 20261109002, 1, ()),
    "STO5690": ("Bannerh Lusk", "Bannerh", REP_A, 20261109003, 0, ("2026-11-10",)),
    "STO5336": ("Bannerc Rush", "Bannerc", REP_A, 20261110001, 2, ()),
    "STO9001": ("Bannerd Ballymun", "Bannerd", REP_B, 20261109001, 2, ("2026-11-12",)),
}


def read(name):
    with open(CONFIG / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def word_map():
    return {row["Heard"]: row["Meant"] for row in read("word_map.csv")}


@pytest.fixture(scope="module")
def tables(word_map):
    stores = {key: {"Store Name": name, "Badge": badge, "SM": sm, "KPI Rep": "", "Route Sort": sort, "Checklist": lines,
                    "Visits": visits} for key, (name, badge, sm, sort, lines, visits) in STORES.items()}
    aliases = lookup.alias_table([{"StoreKey": key, **row} for key, row in stores.items()], word_map)
    return lookup.LookupTables(stores, aliases, lookup.intent_table(read("intents.csv"), word_map), word_map)


def mine(rep):
    return frozenset(key for key, row in STORES.items() if row[2] == rep)


def command(text, word_map, today=FRIDAY, visits=()):
    return lookup.call_command(lookup.prepared(text, word_map), today, visits, word_map)


# ---- the grammar ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, line, outcome", [
    ("2 fixed", 2, "Fixed"), ("2 done", 2, "Fixed"), ("number 2 is sorted", 2, "Fixed"), ("fixed 2", 2, "Fixed"),
    ("1 refused", 1, "Refused"), ("3 no", 3, "Refused"), ("they declined 1", 1, "Refused"),
    ("2 out of stock", 2, "Wholesaler out of stock"), ("2 oos", 2, "Wholesaler out of stock"),
    ("2 wholesaler", 2, "Wholesaler out of stock"), ("2 wholesaler out of stock", 2, "Wholesaler out of stock"),
    ("1 not now", 1, "Not now"), ("skip 1", 1, "Not now"), ("1 later", 1, "Not now"),
    ("two fixed", 2, "Fixed"), ("the second one is done", 2, "Fixed"), ("one fixed", 1, "Fixed"),
    ("line 3 refused please", 3, "Refused"), ("12 fixed", 12, "Fixed"), ("0 fixed", 0, "Fixed"),
    ("2 Out of stock", 2, "Wholesaler out of stock"), ("OK, 2 not now.", 2, "Not now"),
])
def test_one_number_and_one_outcome_log_it(word_map, text, line, outcome):
    assert command(text, word_map) == lookup.CallCommand("outcome", line, outcome, "")


@pytest.mark.parametrize("text", [
    "2", "fixed", "2 3 fixed", "2 fixed refused", "2 not fixed", "2 fixed tills", "sto1619 2 fixed",
    "2 fixed bannerc lusk", "1234 fixed", "2 agreed friday monday", "2 agreed 31 nov", "2 agreed nov",
    "2 agreed 13th", "2 agreed 13 nov 2026", "2 agreed 32 dec", "end call 2", "what was agreed", "anything agreed",
])
def test_anything_else_is_ordinary_text(word_map, text):
    assert command(text, word_map) is None


@pytest.mark.parametrize("text", ["end call", "end the call", "finish call", "finish the call", "call done",
                                  "call finished", "ok end the call please", "end call now"])
def test_end_phrases_end_the_call(word_map, text):
    assert command(text, word_map) == lookup.CallCommand("callend")


def test_end_phrases_are_matched_prepared(word_map):
    assert lookup.end_phrases(word_map) == ["end call", "finish call", "call done", "call finished"]
    assert command("end the call at bannerc lusk", word_map) is None


def test_the_word_lists_agree():
    assert set(lookup.OUTCOME_WORDS.values()) == set(logic.OUTCOME_CHOICES)
    assert not set(lookup.OUTCOME_WORDS) & lookup.CALL_FILLER and "one" not in lookup.CALL_FILLER
    assert not set(lookup.MONTH_WORDS) & lookup.CALL_FILLER and not set(lookup.DAY_WORDS) & lookup.CALL_FILLER
    assert not {"call", "end", "finish", "start"} & lookup.CALL_FILLER
    assert set(lookup.MONTH_WORDS.values()) == set(range(1, 13))


# ---- dates: "agreed" ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word, friday, monday", [
    ("today", "2026-11-06", "2026-11-09"), ("tomorrow", "2026-11-07", "2026-11-10"),
    ("monday", "2026-11-09", "2026-11-16"), ("tuesday", "2026-11-10", "2026-11-10"),
    ("thursday", "2026-11-12", "2026-11-12"), ("friday", "2026-11-13", "2026-11-13"),
    ("saturday", "2026-11-07", "2026-11-14"), ("sunday", "2026-11-08", "2026-11-15"),
])
def test_a_weekday_is_the_next_such_day_after_today(word, friday, monday):
    assert lookup.agreed_day(word, FRIDAY).isoformat() == friday
    assert lookup.agreed_day(word, MONDAY).isoformat() == monday


@pytest.mark.parametrize("text, agreed", [
    ("2 agreed today", "2026-11-06"), ("2 agreed tomorrow", "2026-11-07"), ("2 agreed friday", "2026-11-13"),
    ("2 agreed for next friday", "2026-11-13"), ("2 agreed by monday", "2026-11-09"),
    ("2 agreed 13 nov", "2026-11-13"), ("2 agreed nov 13", "2026-11-13"), ("2 agreed 13th november", "2026-11-13"),
    ("2 agreed for the 13th of november", "2026-11-13"), ("2 agreed november the 13th", "2026-11-13"),
    ("2 agreed 1st dec", "2026-12-01"), ("agreed 2 for 20 nov", "2026-11-20"), ("2 agreed nov 20", "2026-11-20"),
    ("2 agreed 6 nov", "2026-11-06"), ("2 agreed 5 nov", "2027-11-05"), ("2 agreed 3 jan", "2027-01-03"),
    ("2 agreed sept 1", "2027-09-01"), ("2 agree with the manager", "2026-11-16"),
])
def test_agreed_days(word_map, text, agreed):
    assert command(text, word_map, visits=("2026-11-06", "2026-11-16")) == \
        lookup.CallCommand("outcome", 2, "Agreed", agreed)


def test_agreed_with_no_day_is_the_next_visit_after_today_else_a_week_on(word_map):
    assert command("2 agreed", word_map, visits=("2026-11-16", "2026-11-09")).agreed == "2026-11-09"
    assert command("2 agreed", word_map, visits=("2026-11-06", "2026-11-02")).agreed == "2026-11-13"   # today isn't after
    assert command("2 agreed", word_map).agreed == "2026-11-13"
    assert lookup.agreed_default((), date(2026, 12, 28)) == date(2027, 1, 4)


def test_a_day_with_its_month_is_this_year_or_next(word_map):
    assert lookup.month_day(11, 6, FRIDAY) == FRIDAY
    assert lookup.month_day(11, 5, FRIDAY) == date(2027, 11, 5)
    assert lookup.month_day(2, 29, date(2027, 12, 1)) == date(2028, 2, 29)
    assert lookup.month_day(2, 29, FRIDAY) is None and lookup.month_day(11, 31, FRIDAY) is None
    assert command("2 fixed today", word_map) == lookup.CallCommand("outcome", 2, "Fixed", "")   # a day only for Agreed


# ---- resolve, with a call open -------------------------------------------------------------------------------------
def call(tables, text, store="STO1619", last="", viewer=REP_A, visible=None, listed=(), section=""):
    return lookup.resolve(text, tables, viewer, last, visible, listed, section, store, FRIDAY.isoformat())


@pytest.mark.parametrize("text, last, status, store, section", [
    ("start call", "STO1619", "callstart", "STO1619", "Call"),
    ("I'm starting the call", "STO1619", "callstart", "STO1619", "Call"),
    ("start call at Bannerd Lusk", "", "callstart", "STO5486", "Call"),
    ("STO5336 begin call", "", "callstart", "STO5336", "Call"),
    ("start a call", "", "none", "", "CallStart"),
    ("start the call in Lusk", "", "candidates", "", "CallStart"),
])
def test_start_call_finds_its_store_like_any_store_question(tables, text, last, status, store, section):
    result = lookup.resolve(text, tables, REP_A, last)
    assert (result.status, result.store, result.section) == (status, store, section)


def test_start_call_keeps_the_lock_and_picks_from_its_list(tables):
    result = lookup.resolve("start call at Bannerd Ballymun", tables, REP_A, visible=mine(REP_A))
    assert (result.status, result.store, result.section) == ("notyours", "STO9001", "CallStart")
    result = lookup.resolve("2", tables, REP_A, last_candidates=("STO1619", "STO5486"), last_section="CallStart")
    assert (result.status, result.store, result.section) == ("callstart", "STO5486", "Call")


def test_an_outcome_on_the_calls_checklist(tables):
    result = call(tables, "2 agreed friday", last="STO1619")
    assert (result.status, result.store, result.section, result.line, result.outcome, result.agreed) == \
        ("outcome", "STO1619", "Call", 2, "Agreed", "2026-11-13")
    assert call(tables, "2 agreed").agreed == "2026-11-16"                 # its next planned visit after today
    assert call(tables, "1 agreed", store="STO5486").agreed == "2026-11-13"  # no visit planned: a week on


@pytest.mark.parametrize("text, store", [("4 fixed", "STO1619"), ("0 refused", "STO1619"), ("2 fixed", "STO5486"),
                                         ("1 fixed", "STO5690")])
def test_a_number_outside_the_checklist_is_none(tables, text, store):
    result = call(tables, text, store=store)
    assert (result.status, result.store, result.section) == ("none", "", "Call")
    assert result.outcome and result.agreed == ""


def test_end_call_ends_the_open_call(tables):
    result = call(tables, "end the call", last="STO5336")
    assert (result.status, result.store, result.section) == ("callend", "STO1619", "Call")


@pytest.mark.parametrize("text", ["2 fixed", "end call", "end the call", "2 agreed friday", "finish the call",
                                  "1 agreed 13 Nov", "call done", "they declined 3"])
def test_with_no_call_open_an_end_or_an_outcome_says_to_start_a_call(tables, text):
    """8 Nov 2026: with no call open, an end phrase or an outcome is "nocall" (section Call, no store), never a store
    or a question: "end call" named a store whose place word is "end", and "2 agreed friday" asked for Friday's calls."""
    for result in (lookup.resolve(text, tables, REP_A, "STO1619"), lookup.resolve(text, tables, REP_A),
                   lookup.resolve(text, tables, REP_A, "STO1619", today=MONDAY.isoformat()),
                   # A call at a store the asker can't open isn't open for them.
                   call(tables, text, store="STO9001", last="STO1619", visible=mine(REP_A))):
        assert (result.status, result.store, result.section, result.line, result.outcome) == ("nocall", "", "Call", 0, "")


@pytest.mark.parametrize("text, status, section", [("fixed", "none", "Brief"), ("2", "none", "Brief"),
                                                   ("what's missing", "store", "Gaps"), ("friday", "route", "Route"),
                                                   ("start call", "callstart", "Call")])
def test_with_no_call_open_other_words_answer_as_before(tables, text, status, section):
    result = lookup.resolve(text, tables, REP_A, "STO1619")
    assert (result.status, result.section) == (status, section)


def test_a_store_code_and_a_pick_still_win_with_no_call_open(tables):
    assert lookup.resolve("STO5336 2 fixed", tables, REP_A).status == "store"
    result = lookup.resolve("2", tables, REP_A, last_candidates=("STO5486", "STO5336"), last_section="Gaps")
    assert (result.status, result.store) == ("store", "STO5336")
    assert lookup.resolve("2 fixed", tables, REP_A, last_candidates=("STO5486", "STO5336"),
                          last_section="Gaps").status == "nocall"   # 'fixed' isn't a pick word


def test_without_today_the_kind_of_command_is_still_told(tables):
    """resolve's today is only needed with a call open; with none, any fixed day tells an outcome from other text."""
    assert lookup.resolve("1 agreed 13 Nov", tables, REP_A).status == "nocall"
    assert lookup.resolve("1 agreed 31 Nov", tables, REP_A).status != "nocall"   # no such day: no command


@pytest.mark.parametrize("text, last, store, status", [
    ("start call", "STO1619", "STO1619", "callopen"),                 # the open store is the call's
    ("start call at Bannerc Lusk", "STO5336", "STO1619", "callopen"),
    ("STO1619 begin call", "", "STO1619", "callopen"),
    ("start call", "STO5336", "STO5336", "callstart"),                # another store: a new call there
    ("start call at Bannerd Lusk", "STO1619", "STO5486", "callstart"),
])
def test_start_call_at_the_open_calls_store_is_callopen_not_a_new_start(tables, text, last, store, status):
    result = call(tables, text, last=last)
    assert (result.status, result.store, result.section) == (status, store, "Call")
    # A call open at a store the asker can't open isn't theirs: starting one at their own store is a new start.
    result = call(tables, "start call", store="STO9001", last="STO1619", visible=mine(REP_A))
    assert (result.status, result.store) == ("callstart", "STO1619")


def test_a_store_code_and_a_pick_still_win_with_a_call_open(tables):
    assert call(tables, "STO5336 2 fixed").status == "store"
    result = call(tables, "2", listed=("STO5486", "STO5336"), section="Gaps")
    assert (result.status, result.store, result.section) == ("store", "STO5336", "Gaps")
    result = call(tables, "2 fixed", listed=("STO5486", "STO5336"), section="Gaps")
    assert (result.status, result.store, result.line) == ("outcome", "STO1619", 2)
    assert call(tables, "what's missing", last="STO5336").store == "STO5336"   # questions still answer as before


def test_a_call_needs_today():
    with pytest.raises(ValueError):
        lookup.resolve("2 fixed", lookup.LookupTables({"STO1": {"Store Name": "X", "SM": "", "Checklist": 2}}, [], []),
                       call_store="STO1")


# ---- replies and buttons -------------------------------------------------------------------------------------------
STORE = {"key": "STO1619", "name": "Bannerc Lusk", "checklist": [
    {"number": 1, "section": "Call", "rule": "pog-support", "text": "Oral Care planogram: tactical support needed"},
    {"number": 2, "section": "Priorities", "rule": "tills", "text": "Get Product A back at the tills"}]}
SHEET = "Bannerc Lusk (STO1619) · Call sheet\n\nRep A · Next visit Mon 16 Nov\n\n**Call sheet: 1 to check**"


@pytest.fixture(scope="module")
def texts():
    return {**replies.fixed_replies(), "STO1619|Call": SHEET}


def test_call_start_reply_is_the_call_sheet_then_the_checklist(texts):
    assert replies.call_start_reply(texts, STORE) == (
        f"{SHEET}\n\n**This call's checklist**\n\n1. Oral Care planogram: tactical support needed\n"
        "2. Get Product A back at the tills\n\n"
        'Tap an outcome, or say e.g. "1 agreed Friday". Say "end call" when you leave.')
    assert replies.call_start_reply(texts, {**STORE, "checklist": []}) == (
        f"{SHEET}\n\nNothing to log on this call: no asks on the call sheet or in Priorities. "
        'Say "end call" when you leave.')


@pytest.mark.parametrize("minutes, head", [("12", "You're on a call here: 12 minutes so far."),
                                           ("1", "You're on a call here: 1 minute so far."),
                                           ("0", "You're on a call here: 0 minutes so far."),
                                           ("", "You're on a call here."), ("x5", "You're on a call here."),
                                           ("123456", "You're on a call here.")])
def test_start_call_with_the_call_open_says_so_then_gives_the_checklist_again(texts, minutes, head):
    assert replies.call_open_reply(texts, STORE, minutes) == (
        f"{head}\n\n**This call's checklist**\n\n1. Oral Care planogram: tactical support needed\n"
        "2. Get Product A back at the tills\n\n"
        'Tap an outcome, or say e.g. "1 agreed Friday". Say "end call" when you leave.')
    assert replies.call_open_reply(texts, {**STORE, "checklist": []}, minutes) == (
        f"{head}\n\nNothing to log on this call: no asks on the call sheet or in Priorities. "
        'Say "end call" when you leave.')


def test_an_end_or_outcome_with_no_call_open_says_to_start_one(texts):
    assert texts["nocall"] == ('No call open\n\nSay "start call" at the store first, then the line\'s number and the '
                               'outcome, e.g. "1 fixed".')


@pytest.mark.parametrize("outcome, agreed, said", [
    ("Fixed", "", "Fixed"), ("Agreed", "2026-11-13", "Agreed for Fri 13 Nov"), ("Refused", "", "Refused"),
    ("Wholesaler out of stock", "", "Wholesaler out of stock"), ("Not now", "", "Not now"),
])
def test_an_outcome_reply_says_what_was_logged(texts, outcome, agreed, said):
    assert replies.outcome_reply(texts, 2, STORE["checklist"][1], outcome, agreed) == \
        f"Logged: 2. Get Product A back at the tills → {said}"


def test_a_number_outside_the_checklist_names_its_lines(texts):
    assert replies.outcome_range_reply(texts, 7, 3) == ("There's no line 7 on this call's checklist\n\n"
                                                        'Its lines are numbered 1 to 3. Say the number and the outcome, '
                                                        'e.g. "1 fixed".')
    assert replies.outcome_range_reply(texts, 2, 1).endswith('It has one line, number 1. Say e.g. "1 fixed".')
    assert replies.outcome_range_reply(texts, 1, 0).endswith(
        'It has no lines, so there\'s nothing to log. Say "end call" when you leave.')


@pytest.mark.parametrize("log, minutes, text", [
    ("|Fixed|Agreed:2026-11-13|Fixed|Agreed:2026-11-09|Agreed:2026-11-13", "22",
     "Call ended at Bannerc Lusk (STO1619) after 22 minutes\n\n"
     "Fixed 2, agreed 3 (for Mon 9 Nov, Fri 13 Nov), refused 0, wholesaler out of stock 0, not now 0."),
    ("|Refused|Not now", "1", "Call ended at Bannerc Lusk (STO1619) after 1 minute\n\n"
                              "Fixed 0, agreed 0, refused 1, wholesaler out of stock 0, not now 1."),
    ("", "0", "Call ended at Bannerc Lusk (STO1619) after 0 minutes\n\nNothing logged on this call."),
    ("|Wholesaler out of stock", "", "Call ended at Bannerc Lusk (STO1619)\n\n"
                                     "Fixed 0, agreed 0, refused 0, wholesaler out of stock 1, not now 0."),
    ("|Agreed:2026-02-30|Agreed:soon|Agreed|Maybe|fixed", "x5",
     "Call ended at Bannerc Lusk (STO1619)\n\nFixed 0, agreed 3, refused 0, wholesaler out of stock 0, not now 0."),
    ("|Agreed:1999-12-31", "123456", "Call ended at Bannerc Lusk (STO1619)\n\n"
                                     "Fixed 0, agreed 1, refused 0, wholesaler out of stock 0, not now 0."),
])
def test_call_end_sums_up_the_call(texts, log, minutes, text):
    assert replies.call_end_reply(texts, STORE, log, minutes) == text


def test_buttons_carry_their_text_and_each_parses_back(word_map):
    assert replies.call_buttons(0) == "End call|end call"
    groups = replies.call_buttons(2).split("##")
    assert groups[-1] == "End call|end call" and len(groups) == 3
    for number, group in enumerate(groups[:-1], start=1):
        buttons = [button.split("|") for button in group.split("||")]
        assert [title for title, _ in buttons] == [f"{number} {label}" for label in
                                                   ("Fixed", "Agreed", "Refused", "Out of stock", "Not now")]
        for (title, sent), outcome in zip(buttons, logic.OUTCOME_CHOICES):
            found = command(sent, word_map, visits=("2026-11-16",))
            assert (found.kind, found.line, found.outcome) == ("outcome", number, outcome), title
    for button in (replies.BUTTON_START, replies.BUTTON_END, replies.BUTTON_NEXT, replies.call_buttons(3)):
        assert all(len(part.split("|")) == 2 for group in button.split("##") for part in group.split("||"))
        assert "#" not in button.replace("##", "")
