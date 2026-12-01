"""VoiceAI Daily with hand-overs between the hosts (tools/podcast_writer.py): every line of the fixed episode stays word
for word, and the model may only add short questions one host asks the other, with no figure, name or judgement. No
model is needed here: the checks are plain Python, tried on Cara Quill's Monday 9 Nov 2026 episode from this week's
brief.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import podcast  # noqa: E402
import podcast_writer as writer  # noqa: E402

MONDAY = "2026-11-09"


@pytest.fixture(scope="module")
def brief():
    return json.loads((ROOT / "data" / "brief.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def names(brief):
    return writer.name_words(brief)


@pytest.fixture(scope="module")
def fixed(brief):
    return podcast.daily(brief, "Cara Quill", MONDAY, [])


@pytest.fixture(scope="module")
def allowed(fixed):
    return writer.speakers(fixed)


@pytest.mark.parametrize("text, expected", [
    ("€92 a month", {"€92"}), ("92 euros a month", {"€92"}), ("€1,909 a month", {"€1909"}),
    ("up 0.4% on September 2025", {"0.4%", "2025"}), ("up 0.4 per cent", {"0.4%"}),
    ("your seventh call", {"7"}), ("your 7th call", {"7"}), ("11 calls", {"11"}), ("eleven calls", {"11"}),
    ("the next one, what's first?", set()),
])
def test_figures_are_read_however_they_are_written(text, expected):
    assert writer.numbers(text) == expected


def test_the_name_list_holds_stores_products_and_reps_but_not_everyday_words(names):
    assert {"product_b", "product_c", "product_a", "holywell", "bannerd", "cara", "quill"} <= names
    assert not {"line", "get", "the", "store", "next"} & names


@pytest.mark.parametrize("link", ["So, Sam, where's the most at stake?", "And what's on the route, Alex?",
                                  "What's next on the list?", "Over to you, Sam.", "Anything else for Cara?",
                                  "Can I ask what's due today?"])
def test_a_short_question_with_no_figure_name_or_judgement_is_kept(link, names, allowed):
    assert writer.link_problem(link, names, allowed) == ""


@pytest.mark.parametrize("link, why", [
    ("What about the 11 calls?", "a figure"), ("And the seventh one?", "a figure"),
    ("What about Bannerj Holywell?", "a name"), ("Is Bartholomew in today?", "a name"),
    ("Any good news, Sam?", "judges"), ("What's the main concern today?", "judges"),
    ("Hopefully a quiet one?", "judges"),
    ("Let me tell you about the stores today.", "not a question"),
    ("So tell me Sam what else is there on the list for the rep this morning?", "too long"),
    ("", "empty"),
])
def test_a_link_with_a_figure_name_or_judgement_or_that_isnt_a_short_question_is_left_out(link, why, names, allowed):
    assert writer.link_problem(link, names, allowed).startswith(why)


def test_the_models_answer_is_read_one_link_a_line(fixed):
    answer = ("Here you go:\n2: So, Sam, what's on the route?\nLine 3 - Where's the most at stake?\n"
              "4) Alex: And what then?\n4: A second answer for 4?\n99: Out of range?\nNo number here?")
    assert writer.parse(answer, fixed) == {2: "So, Sam, what's on the route?", 3: "Where's the most at stake?",
                                           4: "And what then?"}


def test_links_go_at_the_end_of_the_line_before_said_by_its_host(fixed):
    lines = writer.with_links(fixed, {2: "So, Sam, what's on the route?"})
    assert lines[1].host == fixed.lines[1].host
    assert lines[1].text == fixed.lines[1].text + " So, Sam, what's on the route?"
    assert [line.text for i, line in enumerate(lines) if i != 1] == [line.text for i, line in enumerate(fixed.lines)
                                                                     if i != 1]


def test_the_fixed_episode_and_one_with_good_links_pass(fixed, names):
    assert writer.check(fixed, writer.with_links(fixed, {}), names) == []
    links = {2: "So, what's on the route?", 3: "And where's the most at stake?", 4: "What's next?"}
    assert writer.check(fixed, writer.with_links(fixed, links), names) == []


def test_a_changed_line_a_moved_line_or_a_bad_link_is_refused(fixed, names):
    lines = writer.with_links(fixed, {})
    lines[3].text = "So, " + lines[3].text
    assert any("a line was changed" in problem for problem in writer.check(fixed, lines, names))
    lines = writer.with_links(fixed, {})
    lines[2].host = "Sam" if lines[2].host == "Alex" else "Alex"
    assert any("a line moved" in problem for problem in writer.check(fixed, lines, names))
    lines = writer.with_links(fixed, {3: "What about the 92 there?"})
    assert any("a figure" in problem for problem in writer.check(fixed, lines, names))
    assert writer.check(fixed, writer.with_links(fixed, {})[:-1], names) == ["not the fixed episode's lines"]


def test_links_may_add_at_most_three_tenths_of_the_words(fixed, names):
    links = {index: "So, Alex, what's on the list next then?" for index in writer.slots(fixed)}
    lines = writer.with_links(fixed, links)
    added = sum(len(line.text.split()) for line in lines) - fixed.words()
    problems = writer.check(fixed, lines, names)
    assert (added > fixed.words() * writer.MOST_ADDED) == any("links add" in problem for problem in problems)


def test_the_prompt_carries_every_line_and_asks_for_the_slots(fixed):
    prompt = writer.prompt(fixed)
    assert all(line.text in prompt for line in fixed.lines)
    assert prompt.startswith("<|system|>") and prompt.endswith("<|assistant|>\n")
    assert ", ".join(str(index) for index in writer.slots(fixed)) in prompt


def save(folder, fixed, lines, fingerprint=None):
    record = {"rep": fixed.rep, "day": fixed.day, "fixed": fingerprint or writer.fingerprint(fixed),
              "lines": [{"host": line.host, "text": line.text} for line in lines]}
    (folder / f"{fixed.rep}_{fixed.day}.json").write_text(json.dumps(record), encoding="utf-8")


def test_a_saved_episode_with_links_is_used_with_a_note_saying_so(tmp_path, brief, fixed):
    save(tmp_path, fixed, writer.with_links(fixed, {2: "So, Sam, what's on the route?"}))
    episode = podcast.written(brief, fixed, tmp_path)
    assert episode is not None and episode.lines[1].text.endswith("So, Sam, what's on the route?")
    assert podcast.WRITTEN_NOTE in episode.transcript()


def test_a_saved_episode_is_not_used_when_the_brief_has_changed_or_it_fails_the_checks(tmp_path, brief, fixed):
    assert podcast.written(brief, fixed, tmp_path) is None                       # none saved
    save(tmp_path, fixed, writer.with_links(fixed, {}), fingerprint="0" * 16)
    assert podcast.written(brief, fixed, tmp_path) is None                       # made from another fixed episode
    save(tmp_path, fixed, writer.with_links(fixed, {2: "What about the 99 stores?"}))
    assert podcast.written(brief, fixed, tmp_path) is None                       # edited since: a figure in a link
