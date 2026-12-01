"""The deterministic store and question lookup (tools/store_lookup.py)."""
import csv
from datetime import date
from pathlib import Path

import pytest

import store_lookup as lookup

CONFIG = Path(__file__).resolve().parents[1] / "config"
REP_A, REP_B = "Rep A", "Rep B"
STORES = {
    "STO1619": ("Bannerc Lusk", "Bannerc", REP_A, 20261023001),
    "STO5486": ("Bannerd Lusk", "Bannerd", REP_A, 20261023002),
    "STO5690": ("Bannerh Lusk", "Bannerh", REP_A, 20261030001),
    "STO1653": ("Bannerf bannerr Hollins Cross Lusk", "Bannerf", REP_A, 20261030002),
    "STO5336": ("Bannerc Rush", "Bannerc", REP_A, 20261027001),
    "STO7713": ("Bannerq Rush", "Bannerq", REP_A, 20261103001),
    "STO5487": ("Bannerj Clontarf", "Bannerj", REP_A, 20261102001),
    "STO1787": ("Bannerj Clontarf Vernon", "Bannerj", REP_A, 20261026001),
    "STO6810": ("Bannerm (Post Office) Alderford", "Bannerm", REP_A, 20261022001),
    "STO5478": ("Bannero Alderford", "Bannero", REP_A, 20261026002),
    "STO9001": ("Bannerd Lusk Village", "Bannerd", REP_B, 20261021001),
    "NEW40": ("Bannerc Monaghan", "Bannerc", REP_B, 20261106001),
    "STO8801": ("Bannerg Meakstown", "Bannerg", REP_A, 20261104001),
    "STO8802": ("Bannero Bannerm Kilkenny", "Bannero", REP_B, 20261104002),
    "STO8803": ("Bannerd Kilkenny", "Bannerd", REP_A, 20261104003),
}


def read(name):
    with open(CONFIG / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def tables():
    stores = {key: {"Store Name": name, "Badge": badge, "SM": sm, "Route Sort": sort}
              for key, (name, badge, sm, sort) in STORES.items()}
    word_map = {row["Heard"]: row["Meant"] for row in read("word_map.csv")}
    aliases = lookup.alias_table([{"StoreKey": key, **row} for key, row in stores.items()], word_map)
    return lookup.LookupTables(stores, aliases, lookup.intent_table(read("intents.csv"), word_map), word_map)


def ask(tables, text, viewer=REP_A, visible=None):
    return lookup.resolve(text, tables, viewer, visible=visible)


def mine(rep):
    return frozenset(key for key, row in STORES.items() if row[2] == rep)


def test_normalise_and_word_map():
    assert lookup.normalise("I'm at Bannerc, Lusk!  ") == "im at bannerc lusk"
    assert lookup.normalise("D’Arcy’s") == "darcys"
    word_map = {"banner c": "bannerc", "product_c": "product_c", "bc": "bannerc"}
    assert lookup.apply_word_map(["banner", "c", "product_c"], word_map) == ["bannerc", "product_c"]
    assert lookup.apply_word_map(["bc", "rush"], word_map) == ["bannerc", "rush"]
    assert lookup.prepared("", word_map) == "  "


@pytest.mark.parametrize("text, key", [
    (" sto2071 ", "STO2071"), (" sto 2071 ", "STO2071"), (" sto0000002071 ", "STO2071"), (" new121 ", "NEW121"),
    (" new 121 ", ""), (" store 2066 ", ""), (" sto ", ""),
])
def test_store_codes(text, key):
    assert lookup.code_key(text) == key


def test_aliases_are_unique_and_kinds_are_right(tables):
    pairs = [(row["Alias"], row["StoreKey"]) for row in tables.aliases]
    assert len(pairs) == len(set(pairs))
    lusk = {(row["Alias"], row["Kind"]) for row in tables.aliases if row["StoreKey"] == "STO1619"}
    assert lusk == {("bannerc lusk", lookup.KIND_NAME), ("lusk", lookup.KIND_PLACE)}
    bannerm = {(row["Alias"], row["Kind"]) for row in tables.aliases if row["StoreKey"] == "STO6810"}
    assert bannerm == {("bannerm post office alderford", 1), ("bannerm alderford", 2), ("alderford", 3)}
    bannerf = {row["Alias"] for row in tables.aliases if row["StoreKey"] == "STO1653" and row["Kind"] == 3}
    assert bannerf == {"hollins", "lusk"}


def test_a_stores_other_name_gets_the_same_aliases():
    rows = lookup.alias_table([{"StoreKey": "STO3996", "Store Name": "Bannerd Millbrook Green", "Badge": "Bannerd",
                                "Aka": ["Bannerd Millbrookvale"]}])
    assert {"bannerd millbrook green", "bannerd millbrookvale"} <= {row["Alias"] for row in rows if row["Kind"] == 1}


def test_a_name_that_is_only_a_chain_is_no_alias():
    # Otherwise "the Bannerj in Walkinstown" would open a store called just "Bannerj" (7 Nov 2026).
    assert lookup.store_aliases("STO3323", "Bannerj", "Bannerj") == []
    assert {row["Alias"] for row in lookup.store_aliases("STO3325", "Bannerj Walkinstown", "Bannerj")} == {
        "bannerj walkinstown", "walkinstown"}


@pytest.mark.parametrize("text, status, store, section", [
    ("I'm at Bannerc Lusk, what do I need to know?", "store", "STO1619", "Brief"),
    ("bannerc lusk what's missing", "store", "STO1619", "Gaps"),
    ("STO1619", "store", "STO1619", "Brief"),
    ("sto 1619 how am I doing", "store", "STO1619", "KPIs"),
    ("STO0000001619 core range", "store", "STO1619", "CoreRange"),
    ("NEW40 brief me", "store", "NEW40", "Brief"),
    ("bannerj clontarf", "store", "STO5487", "Brief"),
    ("Bannerj Clontarf Vernon last visit", "store", "STO1787", "LastVisit"),
    ("bannerm alderford talking points", "store", "STO6810", "Talk"),
    ("Bannerd Lusk Village product_a at the tills", "store", "STO9001", "Tills"),
    ("bannerd lusk till sales", "store", "STO5486", "Sales"),
    ("is product_c in at bannerd lusk", "store", "STO5486", "CoreRange"),
    ("what's my distribution at bannero alderford", "store", "STO5478", "Gaps"),
    ("my calls today", "route", "", "Route"),
    ("help", "help", "", "Help"),
    ("hello there", "none", "", "Brief"),
    ("I'm at Bannerc Lusk today", "store", "STO1619", "Brief"),
    ("STO1619 help", "store", "STO1619", "Brief"),
])
def test_resolve(tables, text, status, store, section):
    result = ask(tables, text)
    assert (result.status, result.store, result.section) == (status, store, section)


def test_banner_rush_lists_the_rush_stores_and_never_guesses(tables):
    # No Bannern in Rush: never another chain's store, even when only one store is there.
    result = ask(tables, "I'm in Bannern Rush, what is my distribution")
    assert (result.status, result.candidates, result.section) == ("otherchain", ("STO5336", "STO7713"), "Gaps")
    assert (result.chain, result.matched) == ("bannern", "rush")
    assert lookup.reply_line(result.status, chain=result.chain, place=result.matched) == \
        "There's no Bannern in Rush on your list"


def test_a_chain_not_in_that_town_lists_even_one_store(tables):
    result = ask(tables, "Bannern Meakstown core range")
    assert (result.status, result.candidates, result.section) == ("otherchain", ("STO8801",), "CoreRange")


def test_similar_banner_names_are_different_chains(tables):
    assert ask(tables, "Bannerj Meakstown").status == "otherchain"
    assert ask(tables, "Bannerg Meakstown").store == "STO8801"


def test_a_store_with_two_chain_words_answers_to_either(tables):
    assert ask(tables, "Bannero Kilkenny").store == "STO8802"          # its first chain: an alias of its own
    result = ask(tables, "Bannerm Kilkenny")                             # its second chain: kept among Kilkenny's stores
    assert (result.status, result.store) == ("store", "STO8802")
    assert ask(tables, "Kilkenny").status == "candidates"            # no chain named: both Kilkenny stores


def test_a_chain_where_the_rep_has_no_stores_names_no_other_reps_store(tables):
    result = ask(tables, "Bannern Meakstown", viewer=REP_B, visible=mine(REP_B))
    assert (result.status, result.store, result.candidates) == ("nochain", "", ())
    result = ask(tables, "Bannerd Kilkenny", viewer=REP_B, visible=mine(REP_B))   # the named store exists: Rep A's
    assert (result.status, result.store) == ("notyours", "STO8803")


def test_chains_come_from_every_full_name():
    assert set(lookup.CHAIN_NAMES) == set(lookup.FASCIA_WORDS.values())
    assert lookup.CHAINS[0] in ("bannera", "bannerh") and lookup.CHAINS[-1] == "bannerq"
    assert lookup.chains_in(" bannero bannerm kilkenny ") == ["bannero", "bannerm"]


def test_store_chains_are_read_from_the_alias_table(tables):
    assert tables.chains["STO8802"] == frozenset({"bannero", "bannerm"})
    assert tables.chain_text("STO8802") == " bannerm bannero " and tables.chain_text("STO0") == "  "


LISTED = ("STO1619", "STO5486", "STO5690")


@pytest.mark.parametrize("text, store, section", [
    ("2", "STO5486", "Gaps"), ("number 2", "STO5486", "Gaps"), ("the second one", "STO5486", "Gaps"),
    ("2nd", "STO5486", "Gaps"), ("one", "STO1619", "Gaps"), ("the first", "STO1619", "Gaps"),
    ("3 core range", "STO5690", "CoreRange"), ("number three, how am I doing", "STO5690", "KPIs"),
])
def test_a_number_picks_from_the_list_just_shown(tables, text, store, section):
    result = lookup.resolve(text, tables, REP_A, last_candidates=LISTED, last_section="Gaps")
    assert (result.status, result.store, result.section) == ("store", store, section)


@pytest.mark.parametrize("text, listed", [
    ("6", LISTED), ("2 3", LISTED), ("2", ()), ("bannerj 2", LISTED), ("2 bannern", LISTED),
])
def test_anything_else_is_not_a_pick(tables, text, listed):
    assert lookup.resolve(text, tables, REP_A, last_candidates=listed, last_section="Gaps").status == "none"


@pytest.mark.parametrize("text, last, status, store, section", [
    ("next one", "", "next", "", "Next"),            # the next call, not the first store in the list
    ("top 3", "", "none", "", "Before"),             # what to know first, not the third store; none open
    ("top three", "STO1619", "store", "STO1619", "Before"),   # ...about the open store
    ("number 2 top 3", "", "store", "STO5486", "Before"),     # a number outside the question still picks
])
def test_a_number_inside_a_question_is_not_a_pick(tables, text, last, status, store, section):
    result = lookup.resolve(text, tables, REP_A, last, last_candidates=LISTED, last_section="Gaps")
    assert (result.status, result.store, result.section) == (status, store, section)


def test_a_store_code_wins_over_a_pick_and_the_lock_holds(tables):
    assert lookup.resolve("STO5336 2", tables, REP_A, last_candidates=LISTED).store == "STO5336"
    result = lookup.resolve("2", tables, REP_B, visible=mine(REP_B), last_candidates=("STO9001", "STO1619"))
    assert (result.status, result.store) == ("notyours", "STO1619")
    assert lookup.resolve("1", tables, REP_A, last_candidates=LISTED, last_section="Route").section == "Brief"


def test_a_named_store_wins_over_route_and_help(tables):
    result = ask(tables, "I'm in Rush today")
    assert (result.status, result.section) == ("candidates", "Brief")


@pytest.mark.parametrize("text, status, store, section", [
    ("what's missing?", "store", "STO1619", "Gaps"),
    ("and what about the last visit", "store", "STO1619", "LastVisit"),
    ("ok show me the KPIs please", "store", "STO1619", "KPIs"),
    ("what's missing and last visit", "store", "STO1619", "Gaps"),
    ("and the tills?", "store", "STO1619", "Tills"),
    ("brief me", "store", "STO1619", "Brief"),
    ("bannerj clontarf what's missing", "store", "STO5487", "Gaps"),       # a named store still wins
    ("Bannern Swords, what's missing?", "none", "", "Gaps"),              # a store not in the brief: never the open one
    ("STO99999 what's missing", "none", "", "Gaps"),                    # an unknown store code: never the open one
    ("hello there", "none", "", "Brief"),                               # no question at all
    ("my calls today", "route", "", "Route"),
    ("help", "help", "", "Help"),
])
def test_follow_up_questions_answer_for_the_open_store(tables, text, status, store, section):
    result = lookup.resolve(text, tables, REP_A, last_store="STO1619")
    assert (result.status, result.store, result.section) == (status, store, section)


def test_follow_up_needs_an_open_store(tables):
    # Without an open store the question is never answered for a store: it gets the rep-level list instead.
    for last in ("", "STO0"):
        result = lookup.resolve("what's missing", tables, REP_A, last_store=last)
        assert (result.status, result.store) == ("gaps", "")


def test_a_town_lists_own_stores_first_then_next_visit(tables):
    assert ask(tables, "lusk").candidates == ("STO1619", "STO5486", "STO5690", "STO1653", "STO9001")
    assert ask(tables, "lusk", viewer=REP_B).candidates[0] == "STO9001"


def test_same_text_same_answer(tables):
    assert all(ask(tables, "I'm at the Bannerc in Rush") == ask(tables, "I'm at the Bannerc in Rush") for _ in range(5))
    assert ask(tables, "I'm at the Bannerc in Rush").store == "STO5336"  # fillers (the, in, at, I'm) are dropped


def test_intent_phrases_are_stored_prepared_like_the_text(tables):
    rows = {row["Phrase"]: row["Match"] for row in tables.intents}
    assert rows["product_a at the tills"] == "product_a tills" and rows["what do i need to know"] == "what do need to know"
    assert ask(tables, "product_a on the tills at bannerq rush").section == "Tills"


def test_reply_titles_match_the_tiles():
    import rep_brief_logic as logic
    assert lookup.REPLY_TITLES == {"Brief": "Full brief", **logic.TILE_TITLES}
    # Every reply's section has a question, and so has starting a call (the question a list for "start call" is for).
    assert set(lookup.ASK_PHRASES) == set(lookup.REPLY_TITLES) | {lookup.CALL_START_SECTION}
    assert lookup.PICK_SECTIONS == frozenset(lookup.ASK_PHRASES)


@pytest.mark.parametrize("section", sorted(lookup.REPLY_TITLES))
def test_each_button_phrase_asks_for_its_own_section(tables, section):
    result = ask(tables, f"STO1619 {lookup.ASK_PHRASES[section]}")
    assert (result.status, result.store, result.section) == ("store", "STO1619", section)
    assert lookup.reply_line(result.status, result.store, "Bannerc Lusk", result.section) == \
        f"Bannerc Lusk (STO1619) · {lookup.REPLY_TITLES[section]}"


def test_the_start_call_phrase_starts_a_call(tables):
    result = ask(tables, f"STO1619 {lookup.ASK_PHRASES[lookup.CALL_START_SECTION]}")
    assert (result.status, result.store, result.section) == ("callstart", "STO1619", lookup.CALL_SECTION)


def test_every_intent_phrase_asks_for_its_own_section(tables):
    """No phrase is shadowed: each one, said on its own, gives its own section (prepared phrases never clash)."""
    sections: dict[str, set[str]] = {}
    for row in tables.intents:
        sections.setdefault(row["Match"], set()).add(row["Section"])
    assert {match: found for match, found in sections.items() if len(found) > 1} == {}
    wrong = [(row["Phrase"], lookup.section_for(f" {row['Match']} ", tables.intents)[0]) for row in tables.intents
             if lookup.section_for(f" {row['Match']} ", tables.intents)[0] != row["Section"]]
    assert wrong == []


@pytest.mark.parametrize("text, last, status, store, section", [
    ("call sheet bannerj clontarf", "", "store", "STO5487", "Call"),
    ("what was agreed at bannerd lusk", "", "store", "STO5486", "Call"),
    ("anything agreed?", "STO1619", "store", "STO1619", "Call"),        # a follow-up about the open store
    ("what did they agree", "STO1619", "store", "STO1619", "Call"),
    ("what did we agree", "STO1619", "store", "STO1619", "Call"),
    ("my call sheet", "STO1619", "store", "STO1619", "Call"),           # "my" with a store open: still that store
    ("what did they agree", "", "none", "", "Call"),                    # no store named or open, no rep-level answer
    # The call phrases sit beside the older "call" ones without changing them.
    ("my calls", "", "route", "", "Route"),
    ("last call at bannerq rush", "", "store", "STO7713", "LastVisit"),
    ("next call", "STO1619", "next", "", "Next"),
])
def test_call_sheet_questions(tables, text, last, status, store, section):
    result = lookup.resolve(text, tables, REP_A, last_store=last)
    assert (result.status, result.store, result.section) == (status, store, section)


@pytest.mark.parametrize("text, last, status, store, section, day", [
    ("my KPIs", "", "scorecard", "", "Scorecard", ""),
    ("how am I doing overall", "", "scorecard", "", "Scorecard", ""),
    ("my KPIs", "STO1619", "scorecard", "", "Scorecard", ""),           # rep-level: never the open store
    ("how am I doing", "", "scorecard", "", "KPIs", ""),                # store question, none open: the rep's KPIs
    ("how am I doing", "STO1619", "store", "STO1619", "KPIs", ""),      # ...with a store open: its KPIs tile
    ("my KPIs at Bannerd Lusk", "", "store", "STO5486", "KPIs", ""),     # a named store gets its KPIs tile
    ("league table", "STO1619", "leaderboard", "", "Leaderboard", ""),
    ("where do I rank", "", "leaderboard", "", "Leaderboard", ""),
    ("till gaps", "", "tillgaps", "", "TillGaps", ""),
    ("product_a at the tills", "", "tillgaps", "", "Tills", ""),          # no store open: the till gap report
    ("product_a at the tills", "STO1619", "store", "STO1619", "Tills", ""),
    ("till gaps bannerd lusk", "", "store", "STO5486", "Tills", ""),
    ("core range gaps", "", "coregaps", "", "CoreGaps", ""),
    ("core range", "", "coregaps", "", "CoreRange", ""),
    ("what's missing", "", "gaps", "", "Gaps", ""),
    ("which stores have gaps", "STO1619", "gaps", "", "RouteGaps", ""),
    ("gaps on my route", "", "gaps", "", "RouteGaps", ""),
    ("stores with gaps bannerj clontarf", "", "store", "STO5487", "Gaps", ""),
    ("Bannern Swords, what's missing?", "", "none", "", "Gaps", ""),      # a store not in the brief: no fallback
    ("STO99999 how am I doing", "", "none", "", "KPIs", ""),            # an unknown store code: no fallback
    ("next store", "STO1619", "next", "", "Next", ""),
    ("what's next", "", "next", "", "Next", ""),
    ("where to next", "", "next", "", "Next", ""),
    ("my calls tomorrow", "", "route", "", "Route", "tomorrow"),
    ("where am I on Thursday", "STO1619", "route", "", "Route", "thursday"),
    ("my calls today", "", "route", "", "Route", "today"),
    ("my route", "", "route", "", "Route", ""),
    ("Bannerc Lusk tomorrow", "", "store", "STO1619", "Brief", ""),
    ("what's missing tomorrow", "STO1619", "store", "STO1619", "Gaps", ""),
])
def test_rep_level_questions(tables, text, last, status, store, section, day):
    result = lookup.resolve(text, tables, REP_A, last_store=last)
    assert (result.status, result.store, result.section, result.day) == (status, store, section, day)


@pytest.mark.parametrize("text, status, store, candidates", [
    ("Bannerd Lusk Village", "store", "STO9001", ()),                    # Rep B's own store
    ("Bannerc Lusk", "notyours", "STO1619", ()),                      # Rep A's store: never Rep B's Bannerd Lusk
    ("STO1619 what's missing", "notyours", "STO1619", ()),               # by code: the same
    ("I'm in Lusk", "store", "STO9001", ()),                            # a tie: Rep B's only Lusk store
    ("I'm in Rush", "notyours", "", ()),                                 # a tie of other reps' stores only
    ("Bannern Swords", "none", "", ()),                                    # not in the brief at all
])
def test_the_lock_matches_like_anyone_then_keeps_the_reps_own(tables, text, status, store, candidates):
    result = ask(tables, text, viewer=REP_B, visible=mine(REP_B))
    assert (result.status, result.store, result.candidates) == (status, store, candidates)


def test_the_lock_never_answers_for_an_open_store_the_rep_cant_open(tables):
    result = lookup.resolve("what's missing", tables, REP_B, last_store="STO1619", visible=mine(REP_B))
    assert (result.status, result.store) == ("gaps", "")


def test_a_tie_among_the_reps_own_stores_lists_only_theirs(tables):
    result = ask(tables, "lusk", visible=mine(REP_A))
    assert result.status == "candidates" and "STO9001" not in result.candidates


CALLS = [
    {"key": "STO1619", "date": "2026-10-27", "order": 1}, {"key": "STO5486", "date": "2026-10-27", "order": 2},
    {"key": "STO5690", "date": "2026-10-27", "order": 3}, {"key": "STO1653", "date": "2026-10-29", "order": 1},
    {"key": "STO1619", "date": "2026-10-29", "order": 2},
]


def test_next_call_follows_the_open_store_then_today_then_the_next_day():
    assert lookup.next_call(CALLS, "STO1619", "2026-10-27") == (CALLS[1], 2, 3)
    assert lookup.next_call(list(reversed(CALLS)), "STO1619", "2026-10-27") == (CALLS[1], 2, 3)
    assert lookup.next_call(CALLS, "", "2026-10-27") == (CALLS[0], 1, 3)
    assert lookup.next_call(CALLS, "STO9001", "2026-10-27") == (CALLS[0], 1, 3)   # open store not on today's route
    assert lookup.next_call(CALLS, "STO5690", "2026-10-27") == (CALLS[3], 1, 2)   # last call today: next day's first
    assert lookup.next_call(CALLS, "", "2026-10-28") == (CALLS[3], 1, 2)
    assert lookup.next_call(CALLS, "STO1619", "2026-10-29") is None               # nothing after the last call


def test_gap_calls_are_stores_still_to_visit_each_once_in_call_order():
    gaps = {"STO1619": 2, "STO5690": 1, "STO1653": 0}
    assert lookup.gap_calls(CALLS, gaps, "2026-10-27") == [CALLS[0], CALLS[2]]
    assert lookup.gap_calls(CALLS, gaps, "2026-10-28") == [CALLS[4]]
    assert lookup.gap_calls(CALLS, gaps, "2026-10-30") == []


@pytest.mark.parametrize("word, expected", [
    ("", "2026-10-27"), ("today", "2026-10-27"), ("tomorrow", "2026-10-28"), ("tuesday", "2026-10-27"),
    ("wednesday", "2026-10-28"), ("sunday", "2026-11-01"), ("monday", "2026-11-02"),
])
def test_day_words_mean_today_tomorrow_or_the_next_such_day(word, expected):
    assert lookup.day_date(word, date(2026, 10, 27)).isoformat() == expected   # a Tuesday
