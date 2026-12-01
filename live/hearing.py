"""VoiceAI Live: telling speech from noise, and when a sentence has ended, for live/server.py.

The browser streams the microphone while it listens; the server decides here. Silero VAD (the speech detector that ships
with faster-whisper, silero_vad_v6.onnx) gives the chance that each 32 ms of sound is speech, and Turns turns those (with
the sound's level: the person at the laptop is louder than the room) into events: a sentence starts, the speaker pauses
(start recognising early), carries on, or has finished. Before 9 Nov 2026 the browser decided with a loudness threshold,
which worked on recordings but not on a real laptop microphone in a real room: on the product owner's laptop every sentence ran
to the 15-second limit and came back as noise ("F, F, S-", "Ballybay, Ballybay"), because the room never went quiet
enough by loudness alone.

prepare() trims the quiet after the speech and brings quiet speech up to a steady level before recognition, and
implausible() spots the recogniser's known ways of inventing words from noise. Only numpy is needed here, so the tests
run without the models.
"""
from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512                 # Silero's window: 32 ms at 16 kHz
WINDOW_MS = 32
CONTEXT = 64                 # samples of the previous window Silero sees with each window


class SpeechGate:
    """Silero VAD fed the microphone as it arrives, keeping its state between calls: the same chances as running it on
    the whole recording at once (checked 9 Nov 2026), at about 0.3 ms per 32 ms window on this laptop."""

    def __init__(self, session):
        self.session = session
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.rest = np.zeros(0, dtype=np.float32)
        self.window_db = np.zeros(0, dtype=np.float32)

    def feed(self, audio: np.ndarray) -> np.ndarray:
        """The chance of speech for each whole 32 ms window now complete (the remainder waits for the next call); each
        window's level in dBFS is left in window_db."""
        audio = np.concatenate([self.rest, np.asarray(audio, dtype=np.float32)])
        count = len(audio) // WINDOW
        self.rest = audio[count * WINDOW:]
        if count == 0:
            self.window_db = np.zeros(0, dtype=np.float32)
            return np.zeros(0, dtype=np.float32)
        windows = audio[:count * WINDOW].reshape(count, WINDOW)
        self.window_db = (20 * np.log10(np.maximum(np.sqrt((windows ** 2).mean(axis=1)), 1e-6))).astype(np.float32)
        contexts = np.vstack([self.context[None], windows[:-1, -CONTEXT:]])
        batch = np.ascontiguousarray(np.concatenate([contexts, windows], axis=1), dtype=np.float32)
        out, self.h, self.c = self.session.run(None, {"input": batch, "h": self.h, "c": self.c})
        self.context = windows[-1, -CONTEXT:].copy()
        return np.asarray(out, dtype=np.float32).reshape(-1)


@dataclass(frozen=True)
class TurnRules:
    threshold: float = 0.5       # Silero's chance of speech at or above which a window may be the speaker's
    start_windows: int = 3       # 96 ms of speech in a row starts a sentence
    # A window is the speaker's when Silero hears speech in it and it's within fade_db of the speaker's usual level;
    # the rest (quiet, or voices further off) is the room. The spans allow a stray loud word from the room.
    pause_span: int = 10         # the speaker in at most 1 of the last 10 windows (320 ms): start recognising early
    early_end_span: int = 13     # ... at most 1 of the last 13 (416 ms): end, if the words so far can be answered
    end_span: int = 22           # at most end_allow of the last 22 (704 ms), and the pause rule: the sentence ended
    end_allow: int = 3
    min_speech_ms: int = 250     # less speech than this in a sentence: a cough, a click, a word from across the room
    max_ms: int = 12000          # the longest sentence (questions take well under 8 s)
    # Loudness, as well as Silero: the person at the laptop is louder than voices across the room. Silero rightly
    # calls those speech too, so on 9 Nov 2026 a recording with people talking behind the speaker never ended, and
    # room chatter alone started a "sentence". Chosen on recordings with chatter mixed in: with chatter 12 dB below
    # the speaker, all 26 sentences ended a median 0.59 s after the speech (10 of 26 never ended with a 15 dB fade
    # and no allowance); clean, all 26 ended a median 0.56 s after.
    margin_db: float = 6.0       # to start a sentence, speech this much louder than the room's usual level
    fade_db: float = 10.0        # within a sentence, sound this far below the speaker's usual level is the room's
    # ... and no quieter than the speaker's last sentence by more than ref_drop_db: in the browser, its gain control
    # lifts room chatter between questions, and on 9 Nov 2026 chatter about 12 dB below the speaker started sentences
    # of its own. The allowance grows by ref_decay_db for each second of quiet (no speech heard), up to ref_max_drop_db,
    # for a speaker who has stepped back; not while people are talking, or their chatter would soon get through.
    ref_drop_db: float = 12.0
    ref_decay_db: float = 0.5
    ref_max_drop_db: float = 20.0


class Turns:
    """Sentence start and end from Silero's chance of speech (and the sound's level, when given), 32 ms at a time.
    step() returns "" or the event the window causes: "start", "pause", "resume", "end" (a sentence to answer) or
    "drop" (too little speech in it)."""

    def __init__(self, rules: TurnRules = TurnRules()):
        self.rules = rules
        self.floor_db: float | None = None        # the room's usual level, followed all the time
        self.recent: list[float] = []             # the last few windows' levels (the onset of a sentence)
        self.speaker_ref_db: float | None = None  # the speaker's level in their last sentence
        self.waited_ms = 0                        # quiet (no speech heard) since then
        self.below_ref_db: float | None = None    # how far the sentence just ended was below the speaker's last one
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.onset = 0
        self.speech_ms = 0                        # the speaker's speech in this sentence
        self.quiet_ms = 0                         # since the speaker's last window (the tail prepare() trims)
        self.length_ms = 0
        self.paused = False
        self.can_end_early = False
        self.levels: list[float] = []             # the speaker's levels in this sentence
        self.marks: deque[bool] = deque(maxlen=self.rules.end_span)   # was each recent window the speaker's?

    def speaker_db(self) -> float | None:
        """The speaker's usual level in this sentence (the 80th percentile of their speech), once there's enough."""
        return float(np.percentile(self.levels, 80)) if len(self.levels) >= 5 else None

    def follow_room(self, level_db: float) -> None:
        """The room's usual level: falls quickly to the quieter moments and rises slowly (about 3 s), all the time, so
        steady chatter raises it while a speaker's pauses keep pulling it back down."""
        if self.floor_db is None:
            self.floor_db = min(level_db, -60.0)
        elif level_db < self.floor_db:
            self.floor_db += (level_db - self.floor_db) * 0.1
        else:
            self.floor_db += (level_db - self.floor_db) * 0.01

    def heard(self, span: int) -> int:
        """How many of the last span windows were the speaker's (span or more must have passed, else span)."""
        marks = list(self.marks)
        return sum(marks[-span:]) if len(marks) >= span else span

    def allowance_db(self) -> float:
        """How far below the speaker's last sentence a new one may start."""
        rules = self.rules
        return min(rules.ref_max_drop_db, rules.ref_drop_db + rules.ref_decay_db * self.waited_ms / 1000)

    def loud_enough(self, level_db: float) -> bool:
        """Loud enough to start a sentence: over the room, and not far below the speaker's last sentence."""
        if level_db < self.floor_db + self.rules.margin_db:
            return False
        return self.speaker_ref_db is None or level_db >= self.speaker_ref_db - self.allowance_db()

    def forget_speaker(self) -> None:
        """A different microphone (or person): their last sentence's level says nothing about the next."""
        self.speaker_ref_db, self.waited_ms = None, 0

    def step(self, chance: float, level_db: float | None = None) -> str:
        rules = self.rules
        if level_db is not None:
            self.follow_room(level_db)
        if not self.in_speech:
            loud = True
            if chance < rules.threshold:
                self.waited_ms += WINDOW_MS
            if level_db is not None:
                loud = self.loud_enough(level_db)
                self.recent = (self.recent + [level_db])[-rules.start_windows:]
            self.onset = self.onset + 1 if chance >= rules.threshold and loud else 0
            if self.onset < rules.start_windows:
                return ""
            self.in_speech, self.paused, self.can_end_early = True, False, False
            self.speech_ms = self.length_ms = self.onset * WINDOW_MS
            self.quiet_ms = 0
            self.levels = list(self.recent) if level_db is not None else []
            self.marks.clear()
            self.marks.extend([True] * self.onset)
            return "start"
        self.length_ms += WINDOW_MS
        speaker = self.speaker_db() if level_db is not None else None
        mine = chance >= rules.threshold and (speaker is None or level_db >= speaker - rules.fade_db)
        self.marks.append(mine)
        if mine:
            self.speech_ms += WINDOW_MS
            self.quiet_ms = 0
            if level_db is not None:
                self.levels.append(level_db)
        else:
            self.quiet_ms += WINDOW_MS
        if self.length_ms >= rules.max_ms:
            return self.finish()
        if self.heard(rules.pause_span) <= 1:
            if self.heard(rules.end_span) <= rules.end_allow:
                return self.finish()
            if self.can_end_early and self.heard(rules.early_end_span) <= 1:
                return self.finish()
            if not self.paused and self.speech_ms >= rules.min_speech_ms:
                self.paused = True
                return "pause"
            return ""
        if self.paused and mine:
            # The speaker is back (the pause rule no longer holds): the early recognition is for less than was said.
            self.paused, self.can_end_early = False, False
            return "resume"
        return ""

    def allow_early_end(self) -> str:
        """The words heard at the pause can be answered as they are: end once the speaker's been quiet for
        early_end_span, or now if they already have ("end"); "" otherwise."""
        if not (self.in_speech and self.paused):
            return ""
        self.can_end_early = True
        return self.finish() if self.heard(self.rules.early_end_span) <= 1 else ""

    def done(self) -> str:
        """The speaker says they've finished (tapped the mic or pressed Space while heard): end the sentence now, or
        drop it if there's too little speech in it; "" when there's no sentence."""
        return self.finish() if self.in_speech else ""

    def finish(self) -> str:
        enough = self.speech_ms >= self.rules.min_speech_ms
        self.below_ref_db = None
        if enough and self.speaker_db() is not None:
            # Remember the louder of this sentence and the last (less the allowance it has earned since): chatter can
            # end a sentence too, and the person at the laptop is the louder voice.
            heard = self.speaker_db()
            if self.speaker_ref_db is not None:
                self.below_ref_db = round(self.speaker_ref_db - heard, 1)
                heard = max(heard, self.speaker_ref_db - (self.allowance_db() - self.rules.ref_drop_db))
            self.speaker_ref_db, self.waited_ms = heard, 0
        self.in_speech, self.onset, self.paused, self.can_end_early = False, 0, False, False
        return "end" if enough else "drop"


def prepare(pcm16: bytes, quiet_ms: int = 0, keep_quiet_ms: int = 250, target_rms: float = 0.06,
            max_gain: float = 10.0) -> tuple[bytes, dict]:
    """The sentence as the recogniser should hear it: the quiet after the speech cut to keep_quiet_ms, and quiet speech
    raised (never lowered) so its louder half reaches target_rms, by at most max_gain and without clipping. Long noisy
    tails and very quiet speech are what make Whisper invent words. Returns (pcm16, stats for the log)."""
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    cut = max(0, quiet_ms - keep_quiet_ms) * SAMPLE_RATE // 1000
    if 0 < cut < len(audio) - SAMPLE_RATE // 4:
        audio = audio[:len(audio) - cut]
    else:
        cut = 0
    usable = len(audio) // 320 * 320
    if usable:
        rms = np.sqrt((audio[:usable].reshape(-1, 320) ** 2).mean(axis=1))
        louder = np.sort(rms)[len(rms) // 2:]
        level = float(np.sqrt((louder ** 2).mean()))
    else:
        level = 0.0
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    gain = 1.0
    if level > 1e-6 and peak > 1e-6:
        gain = max(1.0, min(max_gain, target_rms / level, 0.95 / peak))
    out = np.clip(audio * gain, -1.0, 1.0)
    stats = {"level_db": decibels(level), "peak_db": decibels(peak), "gain_db": round(20 * math.log10(gain), 1),
             "trimmed_s": round(cut / SAMPLE_RATE, 2)}
    return (out * 32767).astype(np.int16).tobytes(), stats


def decibels(value: float) -> float:
    """dBFS, floored at -90 (silence)."""
    return round(20 * math.log10(value), 1) if value > 10 ** -4.5 else -90.0


SPELLED_RE = re.compile(r"\b(?:[A-Za-z]-){2,}[A-Za-z]?")


def implausible(text: str, prompt_words: set[str], speech_s: float = 0.0) -> str:
    """Why a transcript looks made up from noise, or overheard, rather than asked ("" if it doesn't). Whisper, unsure,
    spells out letters ("S-A-T-A-T-A"), sticks on a word, or says back the names it was primed with ("Ballybay,
    Ballybay": the prompt lists the rep's places), and can give a word or two for seconds of speech it couldn't make
    out. Thirty words or more is a conversation in the room, not a question to VoiceAI."""
    stripped = str(text or "").strip()
    if not stripped:
        return "nothing heard"
    if SPELLED_RE.search(stripped):
        return "letters spelled out"
    words = re.findall(r"[a-z']+", stripped.lower())
    if not words:
        return "no words"
    counts = Counter(words)
    if max(counts.values()) >= 4 and len(counts) <= 3:
        return "one word repeated"
    if len(words) > len(counts) and all(word in prompt_words for word in words):
        return "only the names it was primed with, repeated"
    if speech_s >= 2.5 and len(words) / speech_s < 0.5:
        return "a word or two for several seconds of speech"
    if len(words) >= 30:
        return "too long to be a question: talk in the room"
    return ""


def prompt_words(prompt: str) -> set[str]:
    """The words in the recogniser's prompt that are names, not everyday words (those can be said for real)."""
    everyday = {"the", "a", "an", "and", "of", "at", "in", "on", "to", "for", "my", "is", "it", "i'm", "im", "what",
                "how", "call", "store", "stores", "street", "road", "centre", "center", "main", "park", "new", "old"}
    return {word for word in re.findall(r"[a-z']+", str(prompt or "").lower()) if len(word) >= 3} - everyday
