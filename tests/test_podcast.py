"""VoiceAI Daily (tools/podcast.py): the rep's podcast episode is the brief's figures in fixed sentences, two hosts in
turn, about two minutes.

The real-brief tests use this week's data/brief.json (Cara Quill, Mon 9 Nov 2026, as the demo); the rules' own tests
use small made-up briefs.
"""
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import podcast  # noqa: E402

MONDAY = "2026-11-09"
CODE_RE = re.compile(r"\b(?:STO|NEW)\d+\b")
FIGURE_RE = re.compile(r"€[\d,]+|\d+(?:\.\d+)?%")


@pytest.fixture(scope="module")
def brief():
    return json.loads((ROOT / "data" / "brief.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cara(brief):
    return podcast.daily(brief, "Cara Quill", MONDAY, [])


def said(episode) -> str:
    return " ".join(line.text for line in episode.lines)


def mini(lines_call=(), sales_caption="", outcomes=None):
    """A brief with one planned rep and one call on Monday 9 Nov 2026."""
    tiles = [{"section": "Before", "title": "Before you go in", "headline": "1 thing", "caption": "", "severity": 2,
              "order": 1, "lines": [{"text": "Product A not at the tills at the latest check", "severity": 2,
                                     "rule": "tills"}]},
             {"section": "Gaps", "title": "Distribution gaps", "headline": "1 line out", "severity": 2, "order": 2,
              "caption": "€50 a month at stake · September 2026", "lines": []},
             {"section": "Call", "title": "Call sheet", "headline": "", "caption": "", "severity": 1, "order": 3,
              "lines": [{"text": text, "severity": 2, "rule": rule} for text, rule in lines_call]}]
    if sales_caption:
        tiles.append({"section": "Sales", "title": "Till sales", "headline": "€400", "caption": sales_caption,
                      "severity": 0, "order": 4, "lines": []})
    store = {"key": "STO1", "name": "Bannerc Testville", "sm": "Test Rep", "kpi_rep": "Test Rep",
             "top_issue": "Product A not at the tills at the latest check", "top_issue_severity": 2, "problems": 1,
             "tiles": tiles}
    rep = {"sm": "Test Rep", "login": "user@example.com", "team": "Convenience", "planned": True,
           "sections": {"Leaderboard": [{"text": "Convenience, October 2026: 1. Ann Other 120 · 2. **Test Rep** 90",
                                         "severity": 1, "rule": "month"}]}}
    return {"sms": [rep], "stores": [store], "route": [{"key": "STO1", "date": MONDAY, "sm": "Test Rep", "order": 1}]}


# ---- this week's brief --------------------------------------------------------------------------------------------------
def test_the_episode_welcomes_the_rep_and_counts_the_days_calls(brief, cara):
    calls = sorted((c for c in brief["route"] if c["sm"] == "Cara Quill" and c["date"] == MONDAY),
                   key=lambda c: int(c["order"]))
    stores = {s["key"]: s for s in brief["stores"]}
    assert cara.lines[0].host == "Alex"
    assert cara.lines[0].text == "Good morning, Cara. This is VoiceAI Daily for Monday 9 November. I'm Alex Brook."
    assert cara.lines[1].text.startswith(f"And I'm Sam Ridge. You've {len(calls)} calls today, starting at "
                                           f"{stores[calls[0]['key']]['name']}")
    assert cara.lines[-1].text == "Good luck today, Cara."
    assert cara.title == "VoiceAI Daily: Monday 9 November"


def test_the_calls_with_most_at_stake_come_first_in_order(brief, cara):
    stores = {s["key"]: s for s in brief["stores"]}
    calls = [(int(c["order"]), stores[c["key"]]) for c in brief["route"]
             if c["sm"] == "Cara Quill" and c["date"] == MONDAY]
    expected = [store["name"] for _, store in podcast.most_at_stake(calls)[:podcast.DIVES]]
    text = said(cara)
    where = [text.index(f"{'The most at stake today is' if n == 0 else 'Then'} {name}") for n, name in enumerate(expected)]
    assert where == sorted(where)
    first = podcast.most_at_stake(calls)[0][1]
    assert f"€{podcast.at_stake(first):,} a month in distribution gaps" in text


def test_every_figure_said_is_in_the_brief(brief):
    for rep in ("Cara Quill", "Nia Pryce"):
        episode = podcast.daily(brief, rep, MONDAY, [])
        source = json.dumps([s for s in brief["stores"] if s["key"] in episode.stores]
                            + [sm for sm in brief["sms"] if sm["sm"] == rep], ensure_ascii=False)
        for figure in FIGURE_RE.findall(said(episode)):
            assert figure in source, (rep, figure)


def test_nothing_said_has_a_store_code_or_markup(brief):
    for rep in ("Cara Quill", "Nia Pryce"):
        for line in podcast.daily(brief, rep, MONDAY, []).lines:
            assert not CODE_RE.search(line.text) and "**" not in line.text and "·" not in line.text, line.text


def test_the_hosts_take_turns(cara):
    assert len(cara.lines) >= 8
    assert all(a.host != b.host for a, b in zip(cara.lines, cara.lines[1:]))
    assert {line.host for line in cara.lines} == set(podcast.HOSTS)


def test_every_reps_episode_on_every_day_of_the_window_fits(brief):
    start = date.fromisoformat(brief["build"]["Window Start"])
    end = date.fromisoformat(brief["build"]["Window End"])
    for rep in brief["sms"]:
        on = start
        while on <= end:
            episode = podcast.daily(brief, rep["sm"], on.isoformat(), [])
            assert 40 <= episode.words() <= podcast.MAX_WORDS, (rep["sm"], on, episode.words())
            on += timedelta(days=1)


def test_the_same_brief_gives_the_same_episode(brief):
    assert podcast.daily(brief, "Cara Quill", MONDAY, []) == podcast.daily(brief, "Cara Quill", MONDAY, [])


def questions(episode) -> list[str]:
    """The hand-over questions: each line's last sentence, when it asks one."""
    found = []
    for line in episode.lines:
        last = re.split(r"(?<=[.!?])\s+", line.text)[-1]
        if last.endswith("?"):
            found.append(last)
    return found


def test_the_hosts_hand_over_with_a_question_the_next_line_answers(cara):
    lines = [line.text for line in cara.lines]
    asks = [i for i, text in enumerate(lines) if text.endswith("?")]
    assert len(asks) >= 5
    stake = next(i for i, text in enumerate(lines) if text.startswith("The most at stake today is"))
    assert stake - 1 in asks and "most at stake" in lines[stake - 1].split(". ")[-1]
    assert lines[1].endswith("?")                                          # the route, after Sam's welcome
    for i in asks:                                                         # said to the host who answers
        other = cara.lines[i + 1].host
        assert cara.lines[i].host != other
        assert all(host not in questions(cara)[asks.index(i)] for host in podcast.HOSTS if host != other)


def test_hand_overs_have_no_figures_or_store_names_and_change_with_the_day(brief, cara):
    stores = {s["name"] for s in brief["stores"]}
    for question in questions(cara):
        assert not re.search(r"\d|€", question) and not any(name in question for name in stores), question
    tuesday = podcast.daily(brief, "Cara Quill", "2026-11-10", [])
    assert questions(podcast.daily(brief, "Cara Quill", MONDAY, [])) == questions(cara)
    assert questions(tuesday) != questions(cara)
    assert len(set(questions(cara))) == len(questions(cara))           # no question twice in an episode


def test_a_rep_with_no_dated_plan_hears_their_stores_with_most_to_fix(brief):
    rep = next(sm for sm in brief["sms"] if not sm.get("planned"))
    episode = podcast.daily(brief, rep["sm"], MONDAY, [])
    text = said(episode)
    assert "You've no dated calls, so here are your 5 stores with most to fix." in text
    assert "call today" not in text and "calls today" not in text and len(episode.stores) == podcast.STORES


def test_a_day_with_no_calls_says_when_the_next_are(brief):
    sunday = "2026-11-15"
    later = sorted({c["date"] for c in brief["route"] if c["sm"] == "Cara Quill" and c["date"] > sunday})
    episode = podcast.daily(brief, "Cara Quill", sunday, [])
    assert "No calls are planned today. Your next calls are on Monday 16 November" in episode.lines[1].text
    assert later[0] == "2026-11-16"


def test_the_league_table_line_is_the_reps_own_team(brief):
    rep = next(sm for sm in brief["sms"] if sm["sm"] == "Cara Quill")
    line = podcast.league(rep)
    assert line.startswith("On the Convenience league table for October 2026, you're ")
    points = re.search(r"with (\d+) points", line).group(1)
    assert f"**Cara Quill** {points}" in json.dumps(rep["sections"]["Leaderboard"], ensure_ascii=False)


# ---- the rules -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("caption, expected", [
    ("October till sales · +12.0% on October 2025", "Good news there: till sales are up 12.0% on October 2025."),
    ("October till sales · +0.4% on October 2025", "Till sales there are up 0.4% on October 2025."),
    ("October till sales · \u221213.1% on October 2025", "Till sales there are down 13.1% on October 2025."),
    ("", None),
])
def test_good_news_only_when_till_sales_are_up_enough(caption, expected):
    episode = podcast.daily(mini(sales_caption=caption), "Test Rep", MONDAY, [])
    text = said(episode)
    assert ("Good news" in text) == bool(expected and expected.startswith("Good news"))
    if expected:
        assert expected in text
    else:
        assert "Till sales" not in text


def test_actions_agreed_earlier_and_due_today_are_said():
    brief = mini(lines_call=[("Agreed on Mon 2 Nov, for Mon 9 Nov: Get Product A at the tills", "agreed:Priorities/tills"),
                             ("Last order Tue 20 Oct, 17 days ago; usually every 21 days", "order")])
    text = said(podcast.daily(brief, "Test Rep", MONDAY, []))
    assert ("1 agreed action is due today. At Bannerc Testville: agreed on Mon 2 Nov, for Mon 9 Nov: Get Product A at "
            "the tills.") in text
    assert "Nothing agreed" not in said(podcast.daily(brief, "Test Rep", MONDAY, []))
    assert "Nothing agreed at earlier visits is due today." in said(podcast.daily(mini(), "Test Rep", MONDAY, []))


def test_the_last_working_days_wins_come_from_the_outcome_log():
    rows = [{"Login": "user@example.com", "Store Name": "Bannerc Testville", "Visit Date": "2026-11-06",
             "Line Text": "Get Product A at the tills", "Outcome": "Fixed"},
            {"Login": "user@example.com", "Store Name": "Bannerc Testville", "Visit Date": "2026-11-05",
             "Line Text": "Get Product C on the shelf (core range)", "Outcome": "Fixed"},
            {"Login": "user@example.com", "Store Name": "Bannerd Elsewhere", "Visit Date": "2026-11-06",
             "Line Text": "Get Product A at the tills", "Outcome": "Fixed"},
            {"Login": "user@example.com", "Store Name": "Bannerc Testville", "Visit Date": "2026-11-06",
             "Line Text": "Get Product B on the shelf (core range)", "Outcome": "Agreed"}]
    text = said(podcast.daily(mini(), "Test Rep", MONDAY, rows))
    assert "Friday's wins: you fixed 1 thing. Fixed at Bannerc Testville: get Product A at the tills." in text
    assert "Product C" not in text and "Elsewhere" not in text and "Product B" not in text
    assert "wins" not in said(podcast.daily(mini(), "Test Rep", MONDAY, []))


@pytest.mark.parametrize("day, before", [("2026-11-09", "2026-11-06"), ("2026-11-10", "2026-11-09"),
                                         ("2026-11-15", "2026-11-13"), ("2026-11-14", "2026-11-13")])
def test_the_last_working_day(day, before):
    assert podcast.last_working_day(day) == before


def test_the_league_table_names_the_leader_and_handles_the_top():
    rep = mini()["sms"][0]
    assert podcast.league(rep) == ("On the Convenience league table for October 2026, you're second, with 90 points; "
                                   "Ann Other leads, with 120.")
    rep["sections"]["Leaderboard"][0]["text"] = "Convenience, October 2026: 1. **Test Rep** 120 · 1. Ann Other 120"
    assert podcast.league(rep) == "On the Convenience league table for October 2026, you're joint top, with 120 points."
    rep["sections"]["Leaderboard"][0]["text"] = "Convenience, October 2026: 1. Ann Other 120 · Test Rep not ranked"
    assert podcast.league(rep) == "On the Convenience league table for October 2026, you're not ranked this month."


def test_an_unknown_rep_is_refused(brief):
    with pytest.raises(ValueError):
        podcast.daily(brief, "Nobody Atall", MONDAY, [])
