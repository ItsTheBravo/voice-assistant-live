"""VoiceAI Live's hearing (live/hearing.py): when a sentence starts and ends, judged from Silero's chance of speech; the
clean-up before recognition; and spotting words the recogniser made up from noise. Runs without the models: a stand-in
takes Silero's place except in the last test, which needs faster-whisper (the voice demo's own Python)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))

import hearing  # noqa: E402

SPEECH, QUIET = 0.9, 0.05


def events(turns, chances):
    """[(window index, event)] for the chances given, one 32 ms window each."""
    found = []
    for index, chance in enumerate(chances):
        event = turns.step(chance)
        if event:
            found.append((index, event))
    return found


def names(found):
    return [event for _, event in found]


# ---- when a sentence starts and ends ---------------------------------------------------------------------------------
def test_a_sentence_starts_after_96_ms_of_speech():
    turns = hearing.Turns()
    assert events(turns, [SPEECH, SPEECH]) == []
    assert turns.step(SPEECH) == "start"


def test_clicks_and_blips_never_start_one():
    turns = hearing.Turns()
    assert events(turns, [SPEECH, SPEECH, 0.1] * 50) == []


def test_quiet_after_speech_starts_recognition_at_about_300_ms_and_ends_at_about_600_ms():
    found = events(hearing.Turns(), [SPEECH] * 20 + [QUIET] * 30)
    assert names(found) == ["start", "pause", "end"]
    assert found[1][0] == 20 + 8      # the 9th quiet window: 288 ms
    assert found[2][0] == 20 + 18     # the 19th: 608 ms


def test_speaking_again_after_a_pause_carries_on():
    found = events(hearing.Turns(), [SPEECH] * 20 + [QUIET] * 12 + [SPEECH] * 10 + [QUIET] * 30)
    assert names(found) == ["start", "pause", "resume", "pause", "end"]


def test_words_that_can_be_answered_end_it_at_about_400_ms():
    turns = hearing.Turns()
    assert names(events(turns, [SPEECH] * 20 + [QUIET] * 9)) == ["start", "pause"]     # 288 ms of quiet
    assert turns.allow_early_end() == ""
    assert [turns.step(QUIET), turns.step(QUIET), turns.step(QUIET)] == ["", "", "end"]  # 320, 352, 384 ms


def test_answerable_words_that_arrive_late_end_it_at_once():
    turns = hearing.Turns()
    events(turns, [SPEECH] * 20 + [QUIET] * 14)                                        # 448 ms of quiet
    assert turns.allow_early_end() == "end"


def test_answerable_words_from_before_the_speaker_carried_on_dont_end_it():
    turns = hearing.Turns()
    events(turns, [SPEECH] * 20 + [QUIET] * 10 + [SPEECH] * 5)                          # paused, then resumed
    assert turns.allow_early_end() == ""
    assert turns.in_speech


def test_too_little_speech_is_dropped_not_answered():
    assert names(events(hearing.Turns(), [SPEECH] * 5 + [QUIET] * 30)) == ["start", "drop"]   # 160 ms: a cough


def test_tapping_to_send_ends_the_sentence_at_once():
    turns = hearing.Turns()
    events(turns, [SPEECH] * 20)
    assert turns.done() == "end" and not turns.in_speech
    assert turns.done() == ""                                                                 # nothing to send
    events(turns, [SPEECH] * 4)
    assert turns.done() == "drop"                                                             # 128 ms: too little


# ---- loudness: the person at the laptop, not the room ----------------------------------------------------------------
def leveled(turns, pairs):
    """[(window index, event)] for (chance, level dBFS) pairs."""
    found = []
    for index, (chance, level) in enumerate(pairs):
        event = turns.step(chance, level)
        if event:
            found.append((index, event))
    return found


def test_once_the_room_is_known_its_chatter_doesnt_start_sentences():
    turns = hearing.Turns()
    chatter = [(SPEECH, -35.0)] * 6 + [(QUIET, -38.0)] * 2                                   # people talking, 3 m off
    found = leveled(turns, [(QUIET, -55.0)] * 30 + chatter * 80)                               # 20 s of it
    assert names(found).count("start") <= 1                                                   # the first, before it knew
    assert turns.floor_db > -42


def test_the_speaker_still_gets_through_the_rooms_chatter():
    turns = hearing.Turns()
    chatter = [(SPEECH, -35.0)] * 6 + [(QUIET, -38.0)] * 2
    leveled(turns, [(QUIET, -55.0)] * 30 + chatter * 80)
    turns.reset()
    found = leveled(turns, [(SPEECH, -20.0)] * 40 + [(SPEECH, -37.0)] * 30)                   # 15+ dB over the room
    assert names(found) == ["start", "pause", "end"]


def test_the_speaker_ending_over_quieter_chatter_ends_the_sentence():
    turns = hearing.Turns()
    pairs = ([(QUIET, -60.0)] * 20 + [(SPEECH, -22.0)] * 40                                    # the speaker, close
             + [(SPEECH, -40.0)] * 40)                                                          # chatter behind, 18 dB down
    found = leveled(turns, pairs)
    assert names(found) == ["start", "pause", "end"]
    assert found[-1][0] == 20 + 40 + 18                                                         # 608 ms after they stopped


def test_the_speakers_own_quieter_syllables_dont_end_it():
    pairs = [(QUIET, -60.0)] * 20 + [(SPEECH, -22.0), (SPEECH, -30.0), (SPEECH, -34.0)] * 30 + [(QUIET, -60.0)] * 25
    assert names(leveled(hearing.Turns(), pairs)) == ["start", "pause", "end"]


def test_a_quiet_microphone_still_starts_a_sentence():
    pairs = [(QUIET, -75.0)] * 30 + [(SPEECH, -52.0)] * 20 + [(QUIET, -75.0)] * 25            # speech at -52 dBFS
    assert names(leveled(hearing.Turns(), pairs)) == ["start", "pause", "end"]


def test_chances_below_one_half_are_not_the_speaker():
    assert names(events(hearing.Turns(), [SPEECH] * 10 + [0.4] * 40)) == ["start", "pause", "end"]


def test_a_stray_word_from_the_room_doesnt_keep_a_sentence_open():
    found = events(hearing.Turns(), [SPEECH] * 20 + ([QUIET] * 6 + [SPEECH]) * 4)       # one word every 224 ms
    assert names(found)[0] == "start" and names(found)[-1] == "end"
    assert found[-1][0] <= 20 + 28                                                        # within 0.9 s of the speaker


def test_a_sentence_ends_at_12_seconds_even_with_no_pause():
    found = events(hearing.Turns(), [SPEECH] * 600)
    assert names(found)[:2] == ["start", "end"]      # (the server stops listening at the end, until the answer's done)
    assert found[1][0] == 374


def test_a_new_sentence_can_follow_a_dropped_one():
    turns = hearing.Turns()
    assert names(events(turns, [SPEECH] * 5 + [QUIET] * 25 + [SPEECH] * 20 + [QUIET] * 25)) == [
        "start", "drop", "start", "pause", "end"]


# ---- the speaker's last sentence: chatter well below it doesn't start one ---------------------------------------------
def spoke(turns, level=-15.0):
    """A sentence at level dBFS in a quiet room: its events."""
    return names(leveled(turns, [(QUIET, -60.0)] * 20 + [(SPEECH, level)] * 40 + [(QUIET, -60.0)] * 25))


def test_once_the_speaker_has_spoken_chatter_well_below_them_doesnt_start_a_sentence():
    turns = hearing.Turns()
    assert spoke(turns) == ["start", "pause", "end"]
    chatter = [(SPEECH, -31.0)] * 6 + [(QUIET, -60.0)] * 2           # 16 dB down; the browser quietens the gaps
    assert "start" not in names(leveled(turns, chatter * 80))          # 20 s of it


def test_the_speaker_a_little_quieter_next_time_still_gets_through():
    turns = hearing.Turns()
    spoke(turns)
    assert spoke(turns, -25.0) == ["start", "pause", "end"]            # 10 dB down


def test_after_some_quiet_a_speaker_who_stepped_back_gets_through():
    turns = hearing.Turns()
    spoke(turns)
    assert "start" not in names(leveled(turns, [(SPEECH, -32.0)] * 4 + [(QUIET, -60.0)] * 5))  # 17 dB down: not yet
    leveled(turns, [(QUIET, -60.0)] * 375)                                                       # 12 s of quiet
    assert spoke(turns, -32.0) == ["start", "pause", "end"]


def test_chatter_far_below_the_speaker_never_starts_one_however_long_the_quiet():
    turns = hearing.Turns()
    spoke(turns)
    leveled(turns, [(QUIET, -60.0)] * 3000)                                                      # 96 s of quiet
    assert turns.allowance_db() == 20.0
    assert "start" not in names(leveled(turns, [(SPEECH, -37.0)] * 6 + [(QUIET, -60.0)] * 2))  # 22 dB down


def test_a_quieter_sentence_doesnt_lower_the_speakers_level():
    turns = hearing.Turns()
    spoke(turns)
    spoke(turns, -25.0)                                                # (perhaps chatter that got through)
    assert turns.speaker_ref_db == pytest.approx(-15.0, abs=0.5)


def test_a_new_microphone_forgets_the_speakers_level():
    turns = hearing.Turns()
    spoke(turns)
    turns.forget_speaker()
    assert spoke(turns, -40.0) == ["start", "pause", "end"]


def test_each_sentence_says_how_far_below_the_speakers_last_it_was():
    turns = hearing.Turns()
    spoke(turns)
    assert turns.below_ref_db is None                                  # the first: nothing to compare it with
    spoke(turns, -25.0)
    assert turns.below_ref_db == pytest.approx(10.0, abs=0.5)
    spoke(turns, -14.0)
    assert turns.below_ref_db == pytest.approx(-1.0, abs=0.5)          # louder than before


# ---- feeding Silero the microphone as it arrives ---------------------------------------------------------------------
class StandIn:
    """Silero's interface: a chance per window (here the window's mean loudness, context included) and state carried."""

    def run(self, _, feeds):
        batch = feeds["input"]
        assert batch.shape[1] == hearing.WINDOW + hearing.CONTEXT
        return np.abs(batch).mean(axis=1, keepdims=True).astype(np.float32), feeds["h"] + len(batch), feeds["c"]


def test_fed_in_pieces_the_gate_gives_the_same_chances_as_in_one_go():
    audio = np.random.default_rng(0).normal(0, 0.1, hearing.WINDOW * 20).astype(np.float32)
    whole = hearing.SpeechGate(StandIn()).feed(audio)
    gate, pieces = hearing.SpeechGate(StandIn()), []
    for at in range(0, len(audio), 700):
        pieces.extend(gate.feed(audio[at:at + 700]))
    assert len(whole) == len(pieces) == 20
    assert np.allclose(whole, pieces)
    assert gate.h[0, 0, 0] == 20      # each window seen once, its state carried to the next


def test_resetting_the_gate_forgets_the_last_sentence():
    gate = hearing.SpeechGate(StandIn())
    gate.feed(np.ones(700, dtype=np.float32))
    gate.reset()
    assert gate.h.sum() == 0 and len(gate.rest) == 0 and not gate.context.any()


# ---- the sound the recogniser is given -------------------------------------------------------------------------------
def tone(seconds, amplitude):
    t = np.arange(int(hearing.SAMPLE_RATE * seconds)) / hearing.SAMPLE_RATE
    return (np.sin(2 * np.pi * 220 * t) * amplitude * 32767).astype(np.int16)


def rms(pcm):
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    return float(np.sqrt((audio ** 2).mean()))


def test_quiet_speech_is_raised_to_a_steady_level():
    out, stats = hearing.prepare(tone(1.0, 0.01).tobytes())
    assert abs(rms(out) - 0.06) < 0.002
    assert stats["gain_db"] > 15 and stats["level_db"] < -40


def test_loud_speech_is_never_lowered_or_clipped():
    loud = tone(1.0, 0.5)
    out, stats = hearing.prepare(loud.tobytes())
    assert stats["gain_db"] == 0.0
    assert np.abs(np.frombuffer(out, dtype=np.int16).astype(int) - loud.astype(int)).max() <= 1


def test_raising_stops_short_of_clipping():
    speech = tone(1.0, 0.01)
    speech[100] = 20000                                   # one loud click
    out, _ = hearing.prepare(speech.tobytes())
    assert np.abs(np.frombuffer(out, dtype=np.int16)).max() <= 0.95 * 32767 + 1


def test_the_quiet_after_speech_is_cut_to_a_quarter_second():
    pcm = np.concatenate([tone(1.0, 0.2), np.zeros(int(hearing.SAMPLE_RATE * 0.7), dtype=np.int16)]).tobytes()
    out, stats = hearing.prepare(pcm, quiet_ms=700)
    assert stats["trimmed_s"] == 0.45
    assert len(out) // 2 == hearing.SAMPLE_RATE + hearing.SAMPLE_RATE // 4


# ---- words made up from noise ----------------------------------------------------------------------------------------
PROMPT = hearing.prompt_words("VoiceAI. Bannerd, Bannerj, Bannerc. Monaghan, Ballybay, Swords, Holywell. Product A, "
                              "Product C, Product B.")


@pytest.mark.parametrize("heard", [
    "Ballybay, Ballybay,",                 # heard on the product owner's laptop, 9 Nov 2026: the prompt said back
    "S-A-T-A-T-A-T-A-T-A-T-A",             # the same day: letters spelled out
    "D-D-D, D-d",
    "Product A, Product A",
    "the the the the",
    "",
])
def test_words_made_up_from_noise_are_doubted(heard):
    assert hearing.implausible(heard, PROMPT, 1.5)


def test_a_word_or_two_for_several_seconds_of_speech_is_doubted():
    assert hearing.implausible("Ballybay,", PROMPT, 4.0)    # 15 seconds of sound, one name back
    assert not hearing.implausible("Ballybay", PROMPT, 1.0)


@pytest.mark.parametrize("heard", [
    "I'm at Bannerj Holywell, what do I need to know?",
    "Bannerj Holywell",
    "Ballybay",
    "End call, end call.",
    "Number one is fixed.",
    "Two agreed for Friday.",
    "What's missing?",
    "Good morning.",
])
def test_real_requests_are_never_doubted(heard):
    assert hearing.implausible(heard, PROMPT, 2.0) == ""


def test_only_names_said_twice_over_is_taken_as_made_up():
    # The price of catching "Ballybay, Ballybay": a rep who says nothing but a store's name twice is asked again.
    assert hearing.implausible("Bannerd Swords, Bannerd Swords", PROMPT, 2.0)
    assert hearing.implausible("I'm at Bannerd Swords, Bannerd Swords", PROMPT, 2.0) == ""


def test_everyday_words_in_the_prompt_dont_count_as_names():
    words = hearing.prompt_words("Bannerd Ashgrove 35 Main Street, Bannerj Holywell, Old Ashby Fenwick Road")
    assert {"bannerd", "ashgrove", "bannerj", "holywell", "ashby", "fenwick"} <= words
    assert not {"main", "street", "road", "old"} & words


# ---- the real Silero (needs faster-whisper: the voice demo's own Python) --------------------------------------------
def test_the_real_silero_fed_in_pieces_matches_one_pass():
    vad = pytest.importorskip("faster_whisper.vad")
    model = vad.get_vad_model()
    rng = np.random.default_rng(3)
    t = np.arange(hearing.SAMPLE_RATE * 3) / hearing.SAMPLE_RATE
    audio = (0.2 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 3 * t) > 0) + rng.normal(0, 0.01, len(t)))
    audio = audio[:len(audio) // hearing.WINDOW * hearing.WINDOW].astype(np.float32)
    whole = model(audio.copy()).reshape(-1)
    gate, pieces = hearing.SpeechGate(model.session), []
    for at in range(0, len(audio), 1111):
        pieces.extend(gate.feed(audio[at:at + 1111]))
    assert np.allclose(whole[:-1], pieces[:len(whole) - 1], atol=1e-5)
