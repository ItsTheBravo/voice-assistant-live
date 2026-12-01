"""VoiceAI Live's brain (live/brain.py): the voice demo answers exactly as the agent does, and says the same facts.

Runs against this week's data/brief.json, as Cara Quill (the demo's rep) on Mon 9 Nov 2026 where a date matters.
"""
import re
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "tools"))

import agent_replies as replies  # noqa: E402
import brain as live  # noqa: E402

MONDAY = datetime(2026, 11, 9, 10, 0)
CODE_RE = re.compile(r"\b(?:STO|NEW)\d+\b")
MARKUP_RE = re.compile(r"\*\*|__|🔴|⚠️|\[[^\]]*\]\(")


@pytest.fixture(scope="module")
def brain():
    return live.Brain()


@pytest.fixture()
def cara(brain):
    return brain.new_session("Cara Quill", today="2026-11-09")


def planned_store(brain, rep="Cara Quill", day="2026-11-09"):
    calls = sorted((c for c in brain.brief["route"] if c["sm"] == rep and c["date"] == day), key=lambda c: int(c["order"]))
    return brain.stores[calls[0]["key"]]


# ---- tidying what was heard ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("heard, cleaned", [
    ("Hey VoiceAI, I'm at Bannerj Holywell", "I'm at Bannerj Holywell"),
    ("client ai what's missing?", "what's missing"),
    ("Um, okay so, how am I doing?", "how am I doing"),
    ("  Start call.  ", "Start call"),
    ("Number one is fixed.", "Number one is fixed"),
    ("hi", ""),
])
def test_wake_words_and_fillers_are_dropped_from_the_start_only(heard, cleaned):
    assert live.clean(heard) == cleaned


@pytest.mark.parametrize("said, kind", [
    ("Thank you", "thanks"), ("Thanks a million!", "thanks"), ("stop", "stop"), ("never mind", "stop"),
    ("say that again", "repeat"), ("goodbye", "bye"), ("what's missing", ""), ("stop at Bannerj", ""),
])
def test_conversation_words_are_whole_phrases_only(said, kind):
    assert live.meta_kind(said) == kind


def test_sentences_for_streaming_join_short_pieces_and_split_long_ones():
    assert live.sentences("Bannerc Ardee. Before you go in: 2 things. Done.") == [
        "Bannerc Ardee. Before you go in: 2 things. Done."]
    assert live.sentences("Bannerd Ashgrove 35 Main Street. Top action: get Product A at the tills.") == [
        "Bannerd Ashgrove 35 Main Street.", "Top action: get Product A at the tills."]
    long = ("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen, "
            "seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five twenty-six "
            "twenty-seven twenty-eight twenty-nine thirty.")
    parts = live.sentences(long)
    assert len(parts) == 2 and " ".join(parts) == long
    assert live.sentences("") == []


def test_long_speech_stops_at_a_sentence_and_points_to_the_screen():
    text = " ".join(f"Sentence number {n} has six words." for n in range(30))
    said = live.capped(text, 20)
    assert said.endswith(live.ON_SCREEN) and len(said.split()) <= 20 + len(live.ON_SCREEN.split())
    assert live.capped("Short. Reply.", 20) == "Short. Reply."


def test_a_call_summary_says_only_the_outcomes_logged():
    assert live.drop_zero_counts("Call ended at X after 3 minutes. Fixed 1, agreed 0, refused 0, wholesaler out of "
                                 "stock 0, not now 0.") == "Call ended at X after 3 minutes. Fixed 1."
    assert live.drop_zero_counts("Call ended at X after 3 minutes. Fixed 0, agreed 1, for Friday 13 November, "
                                 "refused 0, wholesaler out of stock 0, not now 2.") == \
        "Call ended at X after 3 minutes. Agreed 1, for Friday 13 November, not now 2."
    assert live.drop_zero_counts("Call ended at X. Fixed 0, agreed 0, refused 0, wholesaler out of stock 0, not now 0.") \
        == "Call ended at X. Nothing logged on this call."


# ---- the same answers as the agent -----------------------------------------------------------------------------------
def test_every_answer_is_the_agents_answer(brain, cara):
    store = planned_store(brain)
    for text in (f"I'm at {store['name']}, what do I need to know?", "what's missing", "how am I doing",
                 "league table", "my calls today", "next store"):
        before = live.Session(**{**cara.__dict__})
        turn = brain.ask(cara, text, MONDAY)
        agent = replies.answer(brain.data, live.clean(text), before.login, before.last_store, "2026-11-09",
                               before.last_candidates, before.last_section)
        assert (turn["status"], turn["store"], turn["reply"]) == (agent["status"], agent["store"], agent["reply"]), text


def test_spoken_replies_carry_no_codes_or_markup_and_name_the_store(brain, cara):
    store = planned_store(brain)
    for text in (f"{store['key']} what do I need to know", "what's missing", "how am I doing", "give me talking points",
                 "start call", "1 fixed", "end call", "league table", "my calls today", "next store", "help",
                 "purple monkey dishwasher", "end call", "Bannern Rush"):
        turn = brain.ask(cara, text, MONDAY)
        speech = turn["speech"]
        assert speech and not CODE_RE.search(speech) and not MARKUP_RE.search(speech), (text, speech)
        if turn["status"] == "store":
            assert speech.startswith(turn["storeName"].split()[0]), (text, speech)


def test_a_call_from_start_to_end_keeps_the_conversations_memory(brain, cara):
    store = planned_store(brain)
    start = brain.ask(cara, f"I'm at {store['name']}", MONDAY)
    assert start["status"] == "store" and cara.last_store == store["key"]
    begun = brain.ask(cara, "start call", MONDAY)
    assert begun["status"] == "callstart" and begun["call"]["store"] == store["key"]
    assert begun["speech"].startswith("Call started.") and "Your checklist: 1," in begun["speech"]
    assert begun["cards"]["section"] == "Call" and begun["cards"]["checklist"]
    logged = brain.ask(cara, "Number one is fixed.", MONDAY + timedelta(minutes=2))
    assert logged["status"] == "outcome" and logged["outcome"] == "Fixed" and cara.call_log == "|Fixed"
    assert logged["speech"].startswith("Logged. Number 1, ") and logged["speech"].endswith(": fixed.")
    assert logged["call"]["outcomes"] == 1
    agreed = brain.ask(cara, "2 agreed Friday", MONDAY + timedelta(minutes=3))
    if len(store.get("checklist") or []) >= 2:
        assert agreed["status"] == "outcome" and cara.call_log == "|Fixed|Agreed:2026-11-13"
    ended = brain.ask(cara, "end call", MONDAY + timedelta(minutes=7, seconds=40))
    assert ended["status"] == "callend" and ended["call"] is None and cara.call_store == ""
    assert "after 8 minutes" in ended["speech"] and "Fixed 1" in ended["speech"]
    again = brain.ask(cara, "end call", MONDAY + timedelta(minutes=9))
    assert again["status"] == "nocall"


def test_a_misheard_place_is_corrected_once_and_said_back(brain, cara):
    turn = brain.ask(cara, "I'm at Bannerd Swards", MONDAY)
    assert turn["status"] == "store" and turn["corrected"] and "swords" in turn["corrected"]
    assert turn["speech"].startswith(turn["storeName"])


def test_a_word_far_from_anything_known_isnt_guessed(brain, cara):
    turn = brain.ask(cara, "I'm at the zoo", MONDAY)
    assert turn["status"] == "none" and turn["corrected"] == ""


def test_the_lock_holds_and_the_owner_sees_every_store(brain, cara):
    other = next(s for s in brain.stores.values() if s["sm"] != "Cara Quill" and s.get("kpi_rep") != "Cara Quill"
                 and s["name"].startswith("Banneri"))
    assert brain.ask(cara, other["key"], MONDAY)["status"] == "notyours"
    owner = brain.new_session("Me (every store)", today="2026-11-09")
    assert owner.login == brain.owner and brain.ask(owner, other["key"], MONDAY)["status"] == "store"


def test_a_pick_from_the_list_opens_that_store(brain, cara):
    listed = brain.ask(cara, "I'm in Bannern Rush, what's my distribution?", MONDAY)
    assert listed["status"] == "otherchain" and listed["speech"].endswith("Say the number.")
    picked = brain.ask(cara, "the first one", MONDAY)
    assert picked["status"] == "store" and listed["chips"][0]["label"] == f"1. {picked['storeName']}"
    assert picked["section"] == "Gaps"


def test_thanks_repeat_and_stop_never_reach_the_lookup(brain, cara):
    first = brain.ask(cara, "my calls today", MONDAY)
    assert brain.ask(cara, "thank you", MONDAY)["speech"] == "You're welcome."
    assert brain.ask(cara, "say that again", MONDAY)["speech"] == first["speech"]
    assert brain.ask(cara, "stop", MONDAY)["sentences"] == []
    assert cara.turns == 1


def test_the_recogniser_is_told_the_reps_places_first(brain, cara):
    prompt = brain.prompt_for(cara)
    store = planned_store(brain)
    place = next(word for word in re.findall(r"[A-Z][a-z']{3,}", store["name"]) if word.lower() not in
                 ("bannerd", "bannerj", "bannerg", "bannerc", "bannerf", "bannerl", "bannerk", "bannerm", "main", "street"))
    assert prompt.startswith("VoiceAI.") and place in prompt and len(prompt.split()) < 120


def test_the_same_conversation_says_the_same_words(brain):
    def run():
        session = brain.new_session("Cara Quill", today="2026-11-09")
        store = planned_store(brain)
        return [brain.ask(session, text, MONDAY)["speech"] for text in
                (store["name"], "what's missing", "start call", "1 fixed", "end call", "next store")]
    assert run() == run()


# ---- VoiceAI Daily, the podcast (tools/podcast.py) ---------------------------------------------------------------------
@pytest.mark.parametrize("heard", ["Play my podcast", "Today's podcast", "VoiceAI Daily", "Play the daily briefing"])
def test_the_podcast_is_played_in_its_hosts_voices(brain, cara, heard):
    turn = brain.ask(cara, heard, MONDAY)
    assert turn["status"] == "podcast" and turn["reply"].startswith("**VoiceAI Daily: Monday 9 November**")
    assert len(turn["sentences"]) == len(turn["voices"]) == len(turn["hosts"]) > 10
    assert set(turn["voices"]) == set(live.podcast.HOST_VOICES.values()) and turn["hosts"][0] == "Alex"
    for host, voice in zip(turn["hosts"], turn["voices"]):
        assert live.podcast.HOST_VOICES[host] == voice
    assert turn["sentences"][0].startswith("Good morning, Cara. This is VoiceAI Daily for Monday 9 November.")
    assert not CODE_RE.search(turn["speech"]) and not MARKUP_RE.search(turn["speech"])


def test_tomorrows_podcast_is_tomorrows(brain, cara):
    turn = brain.ask(cara, "play tomorrow's podcast", MONDAY)
    assert turn["status"] == "podcast" and "Tuesday 10 November" in turn["reply"]
    assert turn["chips"][-1]["ask"] == "play tomorrow's podcast"


def test_the_podcast_is_each_reps_own(brain):
    owner = brain.new_session("Me (every store)", today="2026-11-09")
    turn = brain.ask(owner, "play my podcast", MONDAY)
    assert turn["status"] == "help" and "Sign in as a rep" in turn["speech"]


@pytest.mark.parametrize("said", ["stop the podcast", "pause the podcast", "Stop playing."])
def test_stopping_the_podcast_doesnt_start_it_again(brain, cara, said):
    turn = brain.ask(cara, said, MONDAY)
    assert turn["kind"] == "meta" and turn["meta"] == "stop"


# ---- unscripted conversation (demo prep, 8 Nov 2026) -------------------------------------------------------------------
@pytest.mark.parametrize("heard", ["Hello", "Good morning", "Hey VoiceAI", "VoiceAI", "Can you hear me?",
                                   "How's it going?"])
def test_a_greeting_is_answered_with_the_days_calls(brain, cara, heard):
    turn = brain.ask(cara, heard, MONDAY)
    first = planned_store(brain)["name"]
    calls = len([c for c in brain.brief["route"] if c["sm"] == "Cara Quill" and c["date"] == "2026-11-09"])
    assert turn["kind"] == "answer" and turn["status"] == "route"
    assert turn["speech"].endswith(f"Cara. You've {calls} calls today, starting at {first}.")
    hello = turn["speech"].split(",")[0]
    assert hello == {"Good morning": "Morning", "Can you hear me?": "Yes"}.get(heard, "Hi")


@pytest.mark.parametrize("heard", ["Grand", "Sound.", "Got it", "Okay", "Great stuff", "No", "Grandi.", "Thank.",
                                   "Ground,", "Ground call,", "Excuse me"])
def test_a_nod_is_not_answered(brain, cara, heard):
    turn = brain.ask(cara, heard, MONDAY)
    assert turn["kind"] == ("meta" if heard == "Thank." else "ignore")
    assert cara.turns == 0


def test_a_known_place_is_never_taken_for_a_conversation_word(brain, cara):
    assert brain.near_meta("rush") == "" and brain.near_meta("grandi") == "ack"
    assert brain.ask(cara, "Rush", MONDAY)["kind"] == "answer"


@pytest.mark.parametrize("heard, status, section", [
    ("What's my day look like?", "route", "Route"),
    ("How many calls have I got?", "route", "Route"),
    ("What's my plan for tomorrow?", "route", "Route"),
    ("Where's my first call?", "next", None),
    ("What's after this?", "next", None),
    ("What's not ranged?", "store", "Gaps"),
    ("What should I order?", "store", "Gaps"),
    ("How much money is at stake?", "store", "Gaps"),
    ("How's the store doing?", "store", "KPIs"),
    ("When was I last here?", "store", "LastVisit"),
    ("Any activations?", "store", "Priorities"),
    ("How's my month going?", "scorecard", None),
])
def test_everyday_phrasings_reach_the_agents_answer(brain, cara, heard, status, section):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    turn = brain.ask(cara, heard, MONDAY)
    assert turn["status"] == status, (heard, turn["corrected"], turn["speech"])
    if section:
        assert turn["section"] == section
    if "tomorrow" in heard:
        assert "Tuesday 10 November" in turn["speech"]


@pytest.mark.parametrize("start, end", [("Starting my call", "Wrap up"), ("Check in", "I'm checking out"),
                                        ("start the visit", "That's me done")])
def test_a_call_starts_and_ends_in_everyday_words(brain, cara, start, end):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    assert brain.ask(cara, start, MONDAY)["status"] == "callstart"
    assert brain.ask(cara, end, MONDAY + timedelta(minutes=5))["status"] == "callend"


def test_an_outcome_said_twice_counts_once_and_the_latest_wins(brain, cara):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    brain.ask(cara, "start call", MONDAY)
    for said in ("number one is fixed", "one done", "3 refused", "three not today"):
        brain.ask(cara, said, MONDAY + timedelta(minutes=2))
    assert cara.call_log == "|Fixed|Not now"
    left = brain.ask(cara, "what's left?", MONDAY + timedelta(minutes=3))
    assert left["status"] == "left" and left["speech"].startswith("Still to log at Bannerj Holywell: 2, ")
    assert "1, " not in left["speech"] and "3, " not in left["speech"] and left["chips"][0]["ask"] == "2 fixed"
    ended = brain.ask(cara, "end call", MONDAY + timedelta(minutes=6))
    assert ended["speech"].endswith("Fixed 1, not now 1.")


def test_the_week_is_counted_from_the_journey_plan(brain, cara):
    turn = brain.ask(cara, "What's my plan for this week?", MONDAY)
    days = Counter(c["date"] for c in brain.brief["route"] if c["sm"] == "Cara Quill"
                   and "2026-11-09" <= c["date"] <= "2026-11-15")
    assert turn["status"] == "week"
    assert turn["speech"].startswith(f"This week: {sum(days.values())} calls over {len(days)} days. Monday "
                                     f"{days['2026-11-09']}, Tuesday {days['2026-11-10']}")


def test_questions_outside_the_brief_get_a_fixed_line(brain, cara):
    assert brain.ask(cara, "Tell me a joke", MONDAY)["speech"] == live.OFF_TOPIC
    promo = brain.ask(cara, "Any promotions on?", MONDAY)
    assert promo["speech"] == live.PROMO_SPEECH and promo["reply"] == live.PROMO_SPEECH
    about = brain.ask(cara, "Who are you?", MONDAY)
    assert about["speech"] == live.ABOUT_SPEECH and not CODE_RE.search(about["speech"])
    assert brain.ask(cara, "Who are yous?", MONDAY)["speech"] == live.ABOUT_SPEECH
    assert brain.ask(cara, "Where does the data come frum?", MONDAY)["status"] == "help"
    data = brain.ask(cara, "Where does the data come from?", MONDAY)
    assert data["speech"].startswith("It all comes from this week's VoiceAI brief") and "(" not in data["speech"]
    assert brain.brief["build"]["Source Summary"] in data["reply"]
    assert brain.ask(cara, "I'm at the zoo", MONDAY)["speech"] != live.OFF_TOPIC
    store_missed = brain.ask(cara, "Bannerj Nowhereville", MONDAY)
    assert store_missed["kind"] == "answer" and "store" in store_missed["speech"]


def test_a_misheard_turn_keeps_the_list_just_offered(brain, cara):
    brain.ask(cara, "I'm in Bannern Rush", MONDAY)
    missed = brain.ask(cara, "the second one", MONDAY)
    assert missed["status"] == "none" and missed["speech"].startswith("There's just one: Bannerc Rush.")
    assert brain.ask(cara, "purple monkey dishwasher", MONDAY)["status"] == "none"
    assert brain.ask(cara, "the first one", MONDAY)["storeName"] == "Bannerc Rush"


@pytest.mark.parametrize("said", ["shut up", "hang on", "please stop"])
def test_more_ways_to_stop(said):
    assert live.meta_kind(said) == "stop"


@pytest.mark.parametrize("heard, status, corrected", [
    ("Start Cool.", "callstart", "start call"),
    ("End call, end call.", "callend", ""),
    ("To agreed for Friday.", "outcome", "2 agreed for friday"),
    ("What left?", "left", ""),
])
def test_mishearings_seen_on_recordings_are_put_right(brain, cara, heard, status, corrected):
    brain.ask(cara, "I'm at Bannerd Swords", MONDAY)
    if status != "callstart":
        brain.ask(cara, "start call", MONDAY)
    if status == "outcome":
        brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
        brain.ask(cara, "start call", MONDAY)
    turn = brain.ask(cara, heard, MONDAY)
    assert turn["status"] == status, (turn["corrected"], turn["speech"])
    assert corrected in turn["corrected"]


@pytest.mark.parametrize("said, expected", [("bannerc dunshaughlin",
                                                                                "bannerc dunshaughlin"),
                                            ("bannerd dunboyne", "bannerd dunboyne"), ("dunleer", "dunleer"),
                                            ("i'm at bannerd's swords", "i'm at bannerd swords"),
                                            ("bannern's in rush", "bannern in rush"), ("end gone", "end call"),
                                            ("where am i on the lead table", "where am i on the league table"),
                                            ("start callin'", "start call"), ("end calls", "end call"),
                                            ("start calling", "start call"), ("end corn", "end call"),
                                            ("end colon", "end call"), ("end coin", "end call"), ("end con", "end call"),
                                            ("start kerr", "start call"),
                                            ("start bannerd swords", "start bannerd swords"),
                                            ("end kilkenny", "end kilkenny")])
def test_a_banner_name_is_heard_as_it_sounds_and_similar_place_names_are_left_alone(said, expected):
    for pattern, phrase in live.BEFORE_PHRASES:
        said = pattern.sub(phrase, said)
    assert said == expected


@pytest.mark.parametrize("said", ["start call", "Start cool.", "Starting my call.", "begin the visit"])
def test_start_call_with_no_store_asks_which_store(brain, cara, said):
    turn = brain.ask(cara, said, MONDAY)
    assert turn["kind"] == "answer" and turn["speech"] == live.NEEDS_STORE
    assert no_store_or_call(cara)


def no_store_or_call(session):
    return not session.call_store and not session.last_store


def test_start_call_with_a_store_open_still_starts_it(brain, cara):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    assert brain.ask(cara, "start call", MONDAY)["status"] == "callstart"


def test_common_words_are_never_taken_for_a_chain(brain):
    for said in ("any banners", "the manner", "a tanner", "bannister"):
        assert brain.chain_fix(said) == "", said


def test_the_recogniser_is_given_names_not_commands(brain, cara):
    prompt = brain.prompt_for(cara)
    assert "call" not in prompt.lower().split() and prompt.endswith("Product E.")


# ---- the quick recogniser (live/server.py: tiny.en first, base.en when a place is named or the words aren't sure) ------
@pytest.mark.parametrize("heard", ["I'm at Bannerj Holywell", "Bannerd Swords, what do I need to know?", "Bannern Rush",
                                   "How's Banneri doing?", "STO12345 what's missing"])
def test_a_store_chain_place_or_code_is_noticed(brain, heard):
    assert brain.names_a_place(heard)


@pytest.mark.parametrize("heard", ["What's missing?", "Start call.", "Number one is fixed.", "Two agreed for Friday.",
                                   "What's left?", "End call.", "How am I doing?", "Where am I on the league table?",
                                   "What's my next call?", "Who are you?", "Thanks.", "Today's podcast", ""])
def test_commands_and_follow_ups_name_no_place(brain, heard):
    assert not brain.names_a_place(heard)


def test_the_quick_words_are_answered_only_when_sure_and_naming_no_place(brain, cara):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    for heard in ("What's missing?", "Start call.", "How am I doing?", "Where am I on the league table?",
                  "What's my next call?", "Thanks."):
        assert brain.quick_ok(cara, heard, MONDAY), heard
    for heard in ("I'm at Bannerd Swords", "Bannern Rush", "Tell me a joke.", "Grand.", "Thanks, sir.", "",
                  "The second one."):
        assert not brain.quick_ok(cara, heard, MONDAY), heard


def test_trying_the_quick_words_changes_nothing(brain, cara):
    brain.ask(cara, "I'm at Bannerj Holywell", MONDAY)
    brain.ask(cara, "start call", MONDAY)
    brain.ask(cara, "1 fixed", MONDAY)
    before = replace(cara, call_outcomes=dict(cara.call_outcomes))
    for heard in ("Two agreed for Friday.", "3 refused", "End call.", "I'm at Bannerd Swords", "next store"):
        brain.quick_ok(cara, heard, MONDAY)
    assert cara == before


def test_help_is_said_with_one_of_the_reps_own_stores_and_no_codes(brain, cara):
    turn = brain.ask(cara, "What can you do?", MONDAY)
    assert turn["status"] == "help" and f"I'm at {planned_store(brain)['name']}," in turn["speech"]
    owner = brain.new_session("Me (every store)", today="2026-11-09")
    said = brain.ask(owner, "help", MONDAY)["speech"]
    assert '" core range"' not in said and not CODE_RE.search(said)
