"""VoiceAI Live: a hands-free voice demo of VoiceAI that runs entirely on this laptop.

    C:\\Users\\you\\Local\\VoiceAI_TTS\\.venv\\Scripts\\python.exe live\\server.py [--port 8765]
    then open http://localhost:8765 in Edge (live\\start_live.ps1 does both).

The browser streams the microphone while it listens (with the browser's echo cancellation); this server tells speech
from noise with Silero VAD and decides when a sentence starts and ends (live/hearing.py), turns the speech into text
with Whisper (faster-whisper on the CPU: tiny.en first, its words answered when they name no place and match an answer,
see Brain.quick_ok; otherwise base.en), answers it with the same fixed
rules as the agent (live/brain.py -> tools/agent_replies.answer) and speaks the answer with Kokoro (the local British
voice built for spoken replies, Local\\VoiceAI_TTS\\tts.py), sentence by sentence so the first words play while the
rest is made. Nothing leaves the laptop: no cloud speech, no AI writing the answers. It listens on 127.0.0.1 only.

Websocket /ws, JSON messages (and binary audio from the browser: 16 kHz mono PCM16):
  browser -> server: hello {persona, today, voice, speed} | listen (streaming starts) | <binary audio, while listening> |
                     done (tapped to send) | mute (streaming stops: speaking, thinking or mic off) | text {text} | stop |
                     settings {...}
  server -> browser: ready {...} | speech_start | partial {text} | speech_dropped (too little speech: a cough, a click) |
                     speech_end (answering; the browser stops streaming until it listens again) | heard {text} |
                     ignored {reason} | answer {...} | audio {turn, index, text, wav (base64)} | audio_end {turn} |
                     error {message}
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from aiohttp import ClientError, WSMsgType, web

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TTS_HOME = Path(os.environ.get("VOICEAI_TTS_HOME", r"C:\Users\you\Local\VoiceAI_TTS"))
for folder in (str(TTS_HOME), str(HERE)):
    if folder not in sys.path:
        sys.path.insert(0, folder)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# The models are already on this laptop: don't ask Hugging Face for a newer version when loading them, so the demo
# starts without internet (a room's Wi-Fi or proxy could otherwise stall or break the start).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Whisper's threads sleep as soon as a step is done instead of spinning for 200 ms: on a busy laptop the spinning took
# CPU from the next step (base.en 1.22 s -> 1.12 s a question, 8 Nov 2026).
os.environ.setdefault("KMP_BLOCKTIME", "0")
# Phonon's runtime (Rust) is fastest here on 2 threads: 1.6 to 1.9 times real time, against 0.9 on all 12 (10 Nov 2026,
# the laptop busy). Read when it loads, so set before.
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import brain as brain_mod  # noqa: E402
import hearing  # noqa: E402
import spoken  # noqa: E402  (tools/, put on the path by brain)

STATIC = HERE / "static"
LOGO = ROOT / "agent_kit" / "logo" / "voiceai-mark-192.png"
CACHE = TTS_HOME / "live_cache"
LOGS = TTS_HOME / "logs"
SAMPLE_RATE = 16000                       # what the browser sends
PARTIAL_EVERY = 2.0                       # seconds of new speech between live captions (short commands get none)
PARTIAL_WINDOW = 8.0                      # live captions look at the last seconds only
MAX_UTTERANCE = 15.0                      # seconds; anything longer is cut (hearing.TurnRules.max_ms ends it there)
PREROLL_S = 0.5                           # sound kept from just before speech is detected, so the first word is whole
# A voice sentence this far (dB) below the rep's last one, that the brain can't place, is the room: on screen only.
# With Edge's gain control off, chatter came in 9-12 dB below the speaker in tests (9 Nov 2026); the rep's own
# sentences varied by 2 dB.
ROOM_DB = 6.0
QUICK_WINDOW = 15.0                       # seconds of sound the quick recogniser looks at (see Ears)
ENGINE = "kokoro-v1.0-fp32+misaki-gb"     # as tools/build_audio.ENGINE: part of every cached clip's key
KOKORO_VOICES = ("bf_emma", "bf_isabella", "bf_alice", "bf_lily", "bm_george", "bm_lewis", "bm_daniel", "bm_fable")
# Phonon (gradium/phonon-31m-en, Apache-2.0; runtime ptts, MIT or Apache-2.0), added 10 Nov 2026 after "TTS is probably
# the worst sounding voices I've ever heard": its British voices, as "phonon:<name>". Heard back by Whisper small.en,
# the same seven-sentence brief had 6.8% (Toby) to 22% (Edwin) of its words wrong, against 27% and 31% for Kokoro's
# Emma and George. It reads text, not phonemes, so the pronunciation list's spellings are used (spoken.respell).
PHONON = TTS_HOME / "models" / "phonon-31m-en"
PHONON_ENGINE = "phonon-31m-en-q8"
PHONON_VOICES = {"Toby": "British male", "Imogen": "British female", "Hugh": "British male", "Maeve": "British female",
                 "Bryony": "British female", "Edwin": "British male"}
VOICES = KOKORO_VOICES + tuple(f"phonon:{name}" for name in PHONON_VOICES
                               if (PHONON / "voices" / f"{name}.safetensors").is_file())
VOICE_LABELS = {**{voice: voice.replace("bf_", "British female · ").replace("bm_", "British male · ")
                   for voice in KOKORO_VOICES},
                **{f"phonon:{name}": f"Phonon · {name} ({kind})" for name, kind in PHONON_VOICES.items()}}
# the product owner chose Phonon's Maeve on 10 Nov 2026, after listening and testing; Kokoro's bf_emma if Phonon isn't there.
DEFAULT_VOICE = "phonon:Maeve" if "phonon:Maeve" in VOICES else "bf_emma"


class Ears:
    """Speech to text: faster-whisper on the CPU, prompted with the words VoiceAI expects.

    window (seconds): Whisper looks at 30 s of sound at a time, padding a short question with silence, and that is most
    of its time on this laptop. With a window, the question is padded to that length instead, and decoding is guarded
    against repeating itself. Measured on 38 recorded questions (8 Nov 2026): tiny.en with a 15 s window took 0.27 s a
    question against 0.65 s, and still got the right answer for every command; base.en with shorter windows mishears
    store names, so it keeps the full 30 s."""

    def __init__(self, model: str, threads: int, window: float | None = None):
        from faster_whisper import WhisperModel
        from faster_whisper.tokenizer import Tokenizer
        self.model_name = model + (f" ({window:g} s window)" if window else "")
        self.window = window
        self.model = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads,
                                  download_root=str(TTS_HOME / "models" / "whisper"))
        self.tokenizer = Tokenizer(self.model.hf_tokenizer, self.model.model.is_multilingual, task="transcribe",
                                   language="en")

    def transcribe(self, pcm16: bytes, prompt: str, final: bool) -> str:
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) < SAMPLE_RATE * 0.35:
            return ""
        if not final:
            audio = audio[-int(SAMPLE_RATE * PARTIAL_WINDOW):]
        if self.window:
            return self.windowed(audio, prompt)
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, initial_prompt=prompt,
                                            without_timestamps=True, condition_on_previous_text=False,
                                            vad_filter=final, temperature=0.0)
        kept = [segment.text.strip() for segment in segments
                if not (final and segment.no_speech_prob > 0.75 and segment.avg_logprob < -0.8)]
        return " ".join(part for part in kept if part).strip()

    def windowed(self, audio: np.ndarray, prompt: str) -> str:
        """The question padded to the window (not 30 s): one encode and a greedy decode that can't repeat a 3-word run,
        at most 48 words' tokens; "" when Whisper thinks there was no speech."""
        import ctranslate2
        features = self.model.feature_extractor(audio)
        size = max(int(self.window * 100), features.shape[-1] + 50)
        size += size % 2
        features = np.pad(features, ((0, 0), (0, max(0, size - features.shape[-1]))))[:, :size]
        tokens = self.model.get_prompt(self.tokenizer, self.tokenizer.encode(" " + prompt.strip()) if prompt else [],
                                       without_timestamps=True)
        encoded = self.model.model.encode(
            ctranslate2.StorageView.from_array(np.ascontiguousarray(features[None], dtype=np.float32)), to_cpu=False)
        result = self.model.model.generate(encoded, [tokens], beam_size=1, max_length=len(tokens) + 48,
                                           suppress_blank=True, suppress_tokens=[-1], no_repeat_ngram_size=3,
                                           repetition_penalty=1.1, return_no_speech_prob=True)[0]
        if result.no_speech_prob > 0.6:
            return ""
        return self.tokenizer.decode(result.sequences_ids[0]).strip()


class Voice:
    """Text to speech, cached by text on disk (outside OneDrive): Kokoro (tts.py) with the VoiceAI pronunciations, or
    a Phonon voice ("phonon:Toby") with their spellings, loaded the first time one is asked for."""

    def __init__(self, threads: int):
        import tts
        self.tts = tts
        self.engine = tts.get_engine("fp32", threads, False)
        self.g2p = tts.british_g2p()
        self.lexicon = spoken.load_lexicon()
        self.spellings = spoken.load_spellings()
        self.phonon = None
        CACHE.mkdir(parents=True, exist_ok=True)

    def warm(self) -> None:
        """Make one sentence for real (not from the cache) so the first answer doesn't pay the engine's start-up: with
        Kokoro, and with Phonon when it is the default voice."""
        _, marked = self.tts.prepare_text("Ready when you are.", self.lexicon, False, True)
        self.engine.create(self.g2p(marked), voice="bf_emma", speed=1.0, is_phonemes=True)
        if DEFAULT_VOICE.startswith("phonon:"):
            self.speak_phonon("Ready when you are.", DEFAULT_VOICE, 1.0)

    def key(self, text: str, voice: str, speed: float) -> str:
        if voice.startswith("phonon:"):
            said = spoken.respell(text, self.spellings)
            return hashlib.sha256(json.dumps([PHONON_ENGINE, voice, round(speed, 2), said]).encode("utf-8")).hexdigest()
        entries = sorted(spoken.lexicon_entries_for(text, self.lexicon).items())
        return hashlib.sha256(json.dumps([ENGINE, voice, round(speed, 2), text, entries]).encode("utf-8")).hexdigest()

    def speak_phonon(self, text: str, voice: str, speed: float, attempt: int = 0) -> tuple[np.ndarray, int]:
        """Phonon picks how to say a sentence with some chance in it; its seed comes from the sentence, so a sentence
        always comes out the same, whatever was said before it (attempt: another seed, to say it again)."""
        if self.phonon is None:
            import ptts
            self.phonon = ptts.TTS(str(PHONON), lang="en", quant="q8")
            self.phonon_delta = 0.0
        delta = round(max(-0.5, min(0.5, 1.0 - speed)), 2)    # faster is negative
        if delta != self.phonon_delta:
            self.phonon.set_conditions({"duration_delta": delta})
            self.phonon_delta = delta
        said = spoken.respell(text, self.spellings)
        seed = int(hashlib.sha256(f"{voice}|{said}|{attempt}".encode("utf-8")).hexdigest()[:12], 16)
        audio = self.phonon.synth(said, voice=voice.split(":", 1)[1], seed=seed)
        return np.asarray(audio, dtype=np.float32), int(self.phonon.sample_rate)

    def wav(self, text: str, voice: str, speed: float) -> tuple[bytes, bool]:
        """(WAV bytes, made now) for one sentence: 24 kHz mono 16-bit."""
        path = CACHE / f"{self.key(text, voice, speed)}.wav"
        if path.exists():
            return path.read_bytes(), False
        return self.make(text, voice, speed), True

    def make(self, text: str, voice: str, speed: float, attempt: int = 0) -> bytes:
        """Say the sentence and keep it in the cache (in place of any made before: warm.py makes a Phonon sentence
        again, with another attempt, when speech recognition doesn't hear one of its figures)."""
        path = CACHE / f"{self.key(text, voice, speed)}.wav"
        if voice.startswith("phonon:"):
            audio, rate = self.speak_phonon(text, voice, speed, attempt)
        else:
            _, marked = self.tts.prepare_text(text, self.lexicon, False, True)
            phonemes = self.g2p(marked)
            audio, rate = self.engine.create(phonemes, voice=voice, speed=speed, is_phonemes=True)
        audio = self.tts.level(audio)
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
        data = buffer.getvalue()
        part = path.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, path)
        return data


class Conversation:
    """One browser tab: its session with the brain, the speech being heard and the reply being spoken."""

    def __init__(self, app: web.Application, ws: web.WebSocketResponse):
        self.app, self.ws = app, ws
        self.brain: brain_mod.Brain = app["brain"]
        self.session = self.brain.new_session()
        self.prompt = self.brain.prompt_for(self.session)
        self.voice, self.speed = DEFAULT_VOICE, 1.0
        self.audio = bytearray()
        self.utterance = 0
        self.partial_at = 0
        self.partial_task: asyncio.Task | None = None
        self.speaking: int | None = None
        self.speak_task: asyncio.Task | None = None
        self.turn = 0
        # Listening: the browser streams the microphone between "listen" and "mute"; Silero (gate) and Turns decide
        # when a sentence starts and ends. The preroll keeps the sound from just before speech is detected.
        self.listening = False
        self.gate = hearing.SpeechGate(app["vad"])
        self.turns = hearing.Turns()
        self.mic = ""                                         # the browser's microphone (a new one: a new speaker level)
        self.preroll: deque[bytes] = deque()
        self.preroll_bytes = 0
        self.prompt_words = hearing.prompt_words(self.prompt)
        self.dropped = 0                                      # sentences dropped as too little speech since the last turn
        self.answering = 0                                    # sentences ended and not yet answered (or ignored)
        self.paused = False                                   # the speaker has gone quiet: recognition has started
        # Recognition started at that pause, for this utterance: (utterance, listen task, its timing).
        self.early: tuple[int, asyncio.Task, dict] | None = None
        self.caption = ""                                     # this sentence's latest live caption
        self.ended_at = 0.0                                   # when the sentence was judged to have ended
        self.recogniser = ""                                  # which recogniser's words the last answer used
        # For the log: when each recogniser started and finished (seconds after it was asked), when the quick words
        # were found answerable, how long before the end recognition began, and the sound's level and speech.
        self.paused_at = 0.0
        self.heard_timing: dict = {}

    async def send(self, **message) -> None:
        if self.ws.closed:
            return
        try:
            await self.ws.send_str(json.dumps(message))
        except (ConnectionError, ClientError):  # the tab closed or reloaded mid-answer: nobody left to tell
            pass

    def busy(self, heard: bool = False) -> bool:
        """Another answer is still being worked out, or one is being spoken: a sentence that gets no answer (or one
        dropped) leaves the screen on it. heard: asked for a sentence that is itself among those being worked out."""
        return self.answering > (1 if heard else 0) or self.speaking is not None

    # ---- hearing ----------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        """No sentence in progress: no audio, no early recognition, no caption."""
        self.audio, self.partial_at, self.caption = bytearray(), 0, ""
        self.paused = False
        self.drop_early()

    def drop_early(self) -> None:
        """Stop the early recognition's next step (a recogniser already running finishes, unheard)."""
        if self.early is not None:
            self.early[1].cancel()
        self.early = None

    def listen_on(self, mic: str = "") -> None:
        """The browser has started streaming the microphone (again): listen afresh. A different microphone forgets the
        speaker's level (Turns compares new sentences with their last one)."""
        if self.turns.in_speech:
            self.utterance += 1
        if mic != self.mic:
            self.turns.forget_speaker()
            self.mic = mic
        self.listening = True
        self.gate.reset()
        self.turns.reset()
        self.preroll.clear()
        self.preroll_bytes = 0
        self.reset()

    def listen_off(self) -> None:
        """The browser has stopped streaming (it's speaking or thinking, or the mic is off): a sentence still being
        heard is dropped."""
        if self.turns.in_speech:
            self.utterance += 1
        self.listening = False
        self.turns.reset()
        self.reset()

    def done(self) -> None:
        """The speaker tapped the mic (or pressed Space) while being heard: they've finished, so the sentence ends now
        (useful with people talking nearby, when the room never goes quiet)."""
        if self.listening:
            event = self.turns.done()
            if event:
                self.on_turn(event)

    def hear(self, chunk: bytes) -> None:
        """Microphone sound from the browser, while it listens: kept (or held as preroll before speech), and run
        through Silero 32 ms at a time; Turns says when a sentence starts, pauses, carries on, ends or is dropped."""
        if not self.listening:
            return
        if self.turns.in_speech:
            if len(self.audio) < (MAX_UTTERANCE + 1) * SAMPLE_RATE * 2:
                self.audio.extend(chunk)
        else:
            self.preroll.append(chunk)
            self.preroll_bytes += len(chunk)
            while self.preroll and self.preroll_bytes - len(self.preroll[0]) >= PREROLL_S * SAMPLE_RATE * 2:
                self.preroll_bytes -= len(self.preroll.popleft())
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        chances = self.gate.feed(samples)
        for chance, level in zip(chances, self.gate.window_db):
            event = self.turns.step(float(chance), float(level))
            if event:
                self.on_turn(event)
                if not self.listening:
                    return
        if self.turns.in_speech and not self.turns.paused:
            new = (len(self.audio) - self.partial_at) / (SAMPLE_RATE * 2)
            if new >= PARTIAL_EVERY and (self.partial_task is None or self.partial_task.done()):
                self.partial_at = len(self.audio)
                self.partial_task = asyncio.create_task(self.partial(self.utterance, bytes(self.audio)))

    def on_turn(self, event: str) -> None:
        if event == "start":
            self.audio = bytearray(b"".join(self.preroll))
            self.preroll.clear()
            self.preroll_bytes = 0
            self.partial_at, self.caption, self.paused = len(self.audio), "", False
            # (An answer being spoken is stopped by the page, when the rep talks over it with "Interrupt by talking":
            # the page also streams while an answer is worked out, and chatter then mustn't cancel it.)
            asyncio.create_task(self.send(type="speech_start"))
        elif event == "pause":
            self.pause()
        elif event == "resume":
            self.resume()
        elif event == "drop":
            self.utterance += 1
            self.dropped += 1
            self.reset()
            asyncio.create_task(self.send(type="speech_dropped", busy=self.busy()))
        elif event == "end":
            self.end_utterance()

    async def listen(self, pcm: bytes, utterance: int, place_named: bool, timing: dict,
                     quiet_ms: int) -> tuple[str, str]:
        """(words, which recogniser) for one sentence, its trailing quiet trimmed and quiet speech raised first
        (hearing.prepare). The quick recogniser goes first, on its own, unless the live caption already names a place:
        its words stand when the brain can answer them as they are (Brain.quick_ok), and then, if this is the speaker's
        pause, the sentence may end early. Otherwise the full recogniser, also on its own. Run side by side, the two
        slowed each other on a busy laptop (8 Nov 2026: the quick one took 0.7-1.4 s instead of 0.3 s)."""
        loop = asyncio.get_running_loop()
        asked = time.perf_counter()
        pcm, levels = hearing.prepare(pcm, quiet_ms)
        timing.update(levels)

        def run(name: str, ears: Ears) -> str:
            timing[f"{name}_start_s"] = round(time.perf_counter() - asked, 3)
            text = ears.transcribe(pcm, self.prompt, True)
            timing[f"{name}_done_s"] = round(time.perf_counter() - asked, 3)
            return text

        if self.app["quick_ears"] is not self.app["ears"] and not place_named:
            text = await loop.run_in_executor(self.app["quick_pool"], run, "quick", self.app["quick_ears"])
            if self.brain.quick_ok(self.session, text):
                if self.utterance == utterance and self.turns.paused:
                    timing["endpoint_s"] = round(time.perf_counter() - asked, 3)
                    if self.turns.allow_early_end() == "end":
                        self.end_utterance()
                return text, "quick"
            timing["quick_heard"] = text
        return await loop.run_in_executor(self.app["stt_pool"], run, "full", self.app["ears"]), "full"

    def pause(self) -> None:
        """The speaker has been quiet for a moment (Turns waits longer before it ends the sentence): start recognising
        what has been said, so the answer is ready sooner if that was the end."""
        self.paused = True
        self.drop_early()
        if len(self.audio) >= SAMPLE_RATE * 2 * 0.35:
            self.paused_at, timing = time.perf_counter(), {}
            task = asyncio.create_task(self.listen(bytes(self.audio), self.utterance,
                                                   self.brain.names_a_place(self.caption), timing,
                                                   self.turns.quiet_ms))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())  # dropped results are fine
            self.early = (self.utterance, task, timing)

    def resume(self) -> None:
        """The speaker carried on: the early recognition is for less than was said."""
        self.paused = False
        self.drop_early()

    async def partial(self, utterance: int, pcm: bytes) -> None:
        """A live caption, from the captions' own recogniser so it never holds up the answer's."""
        loop = asyncio.get_running_loop()
        try:
            text = await loop.run_in_executor(self.app["caption_pool"], self.app["caption_ears"].transcribe, pcm,
                                              self.prompt, False)
        except Exception:  # a live caption is never worth failing over
            return
        if utterance == self.utterance and text:
            self.caption = text
            await self.send(type="partial", text=text)

    def end_utterance(self) -> None:
        """The sentence has ended: answer it, with the recognition started at the speaker's pause when nothing was said
        after it. Listening carries on while the answer is found (the browser streams until the answer plays): when a
        false start (chatter, then ignored) held up the server, the rep's real question said meanwhile was lost
        (9 Nov 2026)."""
        utterance, pcm, early, caption = self.utterance, bytes(self.audio), self.early, self.caption
        quiet_ms, speech_ms, below_db = self.turns.quiet_ms, self.turns.speech_ms, self.turns.below_ref_db
        self.early = None  # this sentence's recognition carries on (reset would drop it)
        self.utterance += 1
        self.reset()
        self.ended_at = time.perf_counter()
        saved = self.keep_audio(pcm, utterance)
        self.answering += 1
        asyncio.create_task(self.send(type="speech_end"))
        task = asyncio.create_task(self.answer_heard(utterance, pcm, early, caption, quiet_ms, speech_ms, saved,
                                                     below_db))
        task.add_done_callback(lambda done: done.cancelled() or not done.exception()
                               or traceback.print_exception(done.exception()))

    async def answer_heard(self, *args, **kwargs) -> None:
        try:
            await self.answer_sentence(*args, **kwargs)
        finally:
            self.answering -= 1

    async def answer_sentence(self, utterance: int, pcm: bytes, early: tuple | None, caption: str, quiet_ms: int,
                              speech_ms: int, saved: str, below_db: float | None = None) -> None:
        started = self.ended_at
        if early is not None and early[0] == utterance:
            task, timing = early[1], early[2]
            timing["early_s"] = round(started - self.paused_at, 3)
        else:
            timing = {}
            task = asyncio.ensure_future(self.listen(pcm, utterance, self.brain.names_a_place(caption), timing,
                                                     quiet_ms))
        try:
            text, self.recogniser = await task
        except Exception:
            text, self.recogniser = "", ""
        heard_in = time.perf_counter() - started
        timing.update(speech_s=round(speech_ms / 1000, 2), dropped_before=self.dropped)
        if below_db is not None:
            timing["below_db"] = below_db
        if saved:
            timing["saved"] = saved
        self.dropped = 0
        self.heard_timing = timing
        doubt = hearing.implausible(text, self.prompt_words, speech_ms / 1000)
        if doubt:
            # Noise or a word it couldn't make out, not something said: say so on screen rather than answer it.
            await self.send(type="ignored", reason="unclear", busy=self.busy(heard=True))
            self.log({"source": "voice", "heard": text, "kind": "unclear", "why": doubt, "stt_s": round(heard_in, 2),
                      "recogniser": self.recogniser, "audio_s": round(len(pcm) / (SAMPLE_RATE * 2), 2), **timing})
            return
        await self.send(type="heard", text=text, seconds=round(heard_in, 2), busy=self.busy(heard=True))
        await self.respond(text, source="voice", heard_in=heard_in, audio_seconds=len(pcm) / (SAMPLE_RATE * 2),
                           below_db=below_db)

    def keep_audio(self, pcm: bytes, utterance: int) -> str:
        """With --keep-audio only (for fixing hearing problems): the sentence as heard, as a WAV on this laptop."""
        folder: Path | None = self.app.get("keep_audio")
        if folder is None:
            return ""
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{utterance}.wav"
        try:
            sf.write(str(folder / name), np.frombuffer(pcm, dtype=np.int16), SAMPLE_RATE, subtype="PCM_16")
        except OSError:
            return ""
        return name

    # ---- answering --------------------------------------------------------------------------------------------------
    async def respond(self, text: str, source: str, heard_in: float = 0.0, audio_seconds: float = 0.0,
                      below_db: float | None = None) -> None:
        started = time.perf_counter()
        last_speech, turns = self.session.last_speech, self.session.turns
        turn = self.brain.ask(self.session, text)
        thought = time.perf_counter() - started
        if (source == "voice" and turn["kind"] == "answer" and turn.get("status") == "none"
                and below_db is not None and below_db >= ROOM_DB):
            # Words it can't place, well below the rep's last sentence: the room, not a question. Answering them
            # (with the help reply) talked over the room and stopped listening, and the rep's "Start call", said
            # meanwhile, was lost (9 Nov 2026, people talking nearby). The turn is undone, so "say that again" still
            # repeats the last real answer.
            self.session.last_speech, self.session.turns = last_speech, turns
            await self.send(type="ignored", reason="room", busy=self.busy(heard=True))
            self.log({"source": source, "heard": text, "kind": "room", "stt_s": round(heard_in, 2),
                      "recogniser": self.recogniser, "audio_s": round(audio_seconds, 2), **self.heard_timing})
            return
        if turn["kind"] == "ignore":
            await self.send(type="ignored", busy=self.busy(heard=source == "voice"))
            if source == "voice":
                self.log({"source": source, "heard": text, "kind": "ignore", "stt_s": round(heard_in, 2),
                          "recogniser": self.recogniser, "audio_s": round(audio_seconds, 2), **self.heard_timing})
            return
        self.turn += 1
        number = self.turn
        await self.stop_speaking()
        await self.send(type="answer", turn=number, source=source, **{k: v for k, v in turn.items() if k != "kind"},
                        kind=turn["kind"], persona=self.persona_name(), seconds=round(thought, 3))
        sent = round(time.perf_counter() - self.ended_at, 2) if source == "voice" and self.ended_at else None
        self.log({"turn": number, "source": source, "heard": text, "kind": turn["kind"], "status": turn.get("status"),
                  "store": turn.get("store"), "corrected": turn.get("corrected"), "stt_s": round(heard_in, 2),
                  "recogniser": self.recogniser if source == "voice" else "", "audio_s": round(audio_seconds, 2),
                  "brain_s": round(thought, 3), "answer_sent_s": sent,
                  **(self.heard_timing if source == "voice" else {})})
        if turn["kind"] == "meta" and turn.get("meta") == "stop":
            await self.send(type="audio_end", turn=number)
            return
        self.speaking = number
        self.speak_task = asyncio.create_task(self.speak(number, turn.get("sentences") or [], turn.get("voices")))

    async def speak(self, number: int, parts: list[str], voices: list[str] | None = None) -> None:
        """Each sentence in turn, in the rep's chosen voice or, where the turn names one (the podcast's hosts), its own."""
        loop = asyncio.get_running_loop()
        first = time.perf_counter()
        try:
            for index, sentence in enumerate(parts):
                if self.speaking != number:
                    return
                voice = voices[index] if voices and index < len(voices) and voices[index] in VOICES else self.voice
                data, made = await loop.run_in_executor(self.app["tts_pool"], self.app["voice"].wav, sentence,
                                                        voice, self.speed)
                if self.speaking != number:
                    return
                await self.send(type="audio", turn=number, index=index, text=sentence, made=made,
                                wav=base64.b64encode(data).decode("ascii"),
                                seconds=round(time.perf_counter() - first, 2) if index == 0 else None)
        except Exception as error:
            await self.send(type="error", message=f"Couldn't speak that: {error}")
        finally:
            if self.speaking == number:
                self.speaking = None
                await self.send(type="audio_end", turn=number)

    async def stop_speaking(self) -> None:
        self.speaking = None
        if self.speak_task is not None and not self.speak_task.done():
            self.speak_task.cancel()

    # ---- settings ---------------------------------------------------------------------------------------------------
    def persona_name(self) -> str:
        login = self.session.login.lower()
        return next((person["name"] for person in self.brain.personas() if person["login"].lower() == login), login)

    def configure(self, message: dict) -> None:
        persona = message.get("persona")
        today = brain_mod.demo_date(message.get("today") or "")
        if persona is not None and self.brain.login_for(persona) != self.session.login:
            self.session = self.brain.new_session(persona, today)
            self.prompt = self.brain.prompt_for(self.session)
            self.prompt_words = hearing.prompt_words(self.prompt)
        if message.get("today") is not None:
            self.session.today = today
        if message.get("voice") in VOICES:
            self.voice = message["voice"]
        if message.get("speed"):
            self.speed = min(1.3, max(0.8, float(message["speed"])))

    def log(self, row: dict) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        row = {"at": datetime.now().isoformat(timespec="seconds"), "persona": self.persona_name(), **row}
        with open(LOGS / f"live_{datetime.now():%Y%m%d}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")


async def websocket(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=30)
    await ws.prepare(request)
    talk = Conversation(request.app, ws)
    async for message in ws:
        try:
            if message.type == WSMsgType.BINARY:
                talk.hear(message.data)
                continue
            if message.type != WSMsgType.TEXT:
                continue
            data = json.loads(message.data)
            kind = data.get("type")
            if kind == "hello":
                talk.configure(data)
                await talk.send(type="ready", persona=talk.persona_name(), login=talk.session.login,
                                today=talk.brain.today_of(talk.session, datetime.now()), voice=talk.voice,
                                speed=talk.speed, stt=request.app["ears"].model_name)
            elif kind == "listen":
                talk.listen_on(str(data.get("mic") or ""))
            elif kind == "mute":
                talk.listen_off()
            elif kind == "done":
                talk.done()
            elif kind == "text":
                await talk.respond(str(data.get("text") or ""), source=data.get("source") or "typed")
            elif kind == "stop":
                await talk.stop_speaking()
            elif kind == "settings":
                talk.configure(data)
        except Exception as error:  # one bad message must not end the conversation
            traceback.print_exc()
            await talk.send(type="error", message=str(error))
    await talk.stop_speaking()
    return ws


async def config(request: web.Request) -> web.Response:
    brain: brain_mod.Brain = request.app["brain"]
    return web.json_response({"personas": brain.personas(), "default": brain_mod.DEFAULT_PERSONA, "voices": VOICES,
                              "voiceLabels": VOICE_LABELS, "defaultVoice": DEFAULT_VOICE,
                              "built": brain.brief["build"]["Built At"], "window": [brain.data.window_start,
                                                                                    brain.data.window_end],
                              "dataNote": brain.brief["build"]["Data Note"], "stt": request.app["ears"].model_name})


async def health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "stt": request.app["ears"].model_name, "voices": VOICES})


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


async def logo(request: web.Request) -> web.FileResponse:
    return web.FileResponse(LOGO)


@web.middleware
async def no_store(request: web.Request, handler):
    """Always the latest page and scripts: the demo is edited and reloaded often, and it all comes from this laptop."""
    response = await handler(request)
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


async def watch_loop(app: web.Application) -> None:
    """Note in the server's log whenever the server was held up for more than half a second (a pause the rep hears)."""
    while True:
        started = time.perf_counter()
        await asyncio.sleep(0.1)
        late = time.perf_counter() - started - 0.1
        if late > 0.5:
            print(f"{datetime.now():%H:%M:%S} held up {late:.1f}s", flush=True)


async def start_watch(app: web.Application) -> None:
    app["watch"] = asyncio.create_task(watch_loop(app))


def build_app(stt_model: str, stt_threads: int, tts_threads: int, quick_model: str = "tiny.en",
              keep_audio: Path | None = None) -> web.Application:
    app = web.Application(middlewares=[no_store])
    started = time.perf_counter()
    app["brain"] = brain_mod.Brain()
    # Silero VAD, as faster-whisper ships it: each conversation feeds it the microphone (hearing.SpeechGate).
    from faster_whisper.vad import get_vad_model
    app["vad"] = get_vad_model().session
    hearing.SpeechGate(app["vad"]).feed(np.zeros(hearing.WINDOW * 4, dtype=np.float32))
    if keep_audio is not None:
        keep_audio.mkdir(parents=True, exist_ok=True)
    app["keep_audio"] = keep_audio
    app["ears"] = Ears(stt_model, stt_threads)
    # The quick recogniser answers commands and follow-ups in about a quarter of the time (Brain.quick_ok decides
    # when); live captions use a second copy of it, so they never queue ahead of an answer. Without one, base.en
    # does both.
    app["quick_ears"] = Ears(quick_model, 4, QUICK_WINDOW) if quick_model else app["ears"]
    app["caption_ears"] = Ears(quick_model, 2, QUICK_WINDOW) if quick_model else Ears(stt_model, 2)
    app["voice"] = Voice(tts_threads)
    app["stt_pool"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
    app["quick_pool"] = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="quick") if quick_model
                         else app["stt_pool"])
    app["caption_pool"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="captions")
    app["tts_pool"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
    # Warm the models so the first question is as quick as the rest: silence loads the speech filter, quiet noise
    # (no filter) runs Whisper itself, and the voice makes a sentence that isn't cached.
    app["voice"].warm()
    noise = (np.random.default_rng(0).normal(0, 300, SAMPLE_RATE * 2)).astype(np.int16).tobytes()
    for ears in {id(e): e for e in (app["ears"], app["quick_ears"], app["caption_ears"])}.values():
        ears.transcribe(np.zeros(SAMPLE_RATE, dtype=np.int16).tobytes(), "VoiceAI", True)
        ears.transcribe(noise, "VoiceAI", False)
    quick = f", quick {app['quick_ears'].model_name}" if quick_model else ""
    kept = f"; keeping heard audio in {keep_audio}" if keep_audio is not None else ""
    print(f"VoiceAI Live ready in {time.perf_counter() - started:.1f}s (speech recognition {stt_model}{quick}, "
          f"speech detection Silero VAD{kept})", flush=True)
    app.router.add_get("/", index)
    app.router.add_get("/ws", websocket)
    app.router.add_get("/api/config", config)
    app.router.add_get("/api/health", health)
    app.router.add_get("/logo.png", logo)
    app.router.add_static("/static/", STATIC)
    app.on_startup.append(start_watch)
    return app


def outrank_background() -> None:
    """Above-normal priority for the server, so on a busy laptop (IT scripts, indexing, other apps) the answer's
    recognition gets the CPU first. Measured 8 Nov 2026 with background work using about 70% of the CPU: the quick
    recogniser took 0.55-1.0 s instead of 0.74-1.45 s. Not "high": the browser drawing the page must keep up too."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS


def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceAI Live: the local voice demo")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stt", default="base.en", help="Whisper model: base.en (default) or small.en")
    parser.add_argument("--quick-stt", default="tiny.en",
                        help='the quick recogniser for commands and follow-ups (default tiny.en; "" for none)')
    parser.add_argument("--stt-threads", type=int, default=4)
    parser.add_argument("--tts-threads", type=int, default=8)
    parser.add_argument("--log-dir", default="", help="write what the server prints to live_server.log and its "
                                                      "errors to live_server_errors.log in this folder")
    parser.add_argument("--keep-audio", default="", help="for fixing hearing problems only: save each sentence heard "
                                                         "as a WAV in this folder (off by default: no audio is kept)")
    args = parser.parse_args()
    if args.log_dir:
        # The start script launches the server on its own (no redirection), so it isn't tied to the window or shell
        # that started it; the server keeps its own logs instead.
        folder = Path(args.log_dir)
        folder.mkdir(parents=True, exist_ok=True)
        sys.stdout = open(folder / "live_server.log", "w", encoding="utf-8", buffering=1)
        sys.stderr = open(folder / "live_server_errors.log", "w", encoding="utf-8", buffering=1)
    outrank_background()
    app = build_app(args.stt, args.stt_threads, args.tts_threads, args.quick_stt,
                    Path(args.keep_audio) if args.keep_audio else None)
    (TTS_HOME / "logs").mkdir(parents=True, exist_ok=True)
    (TTS_HOME / "logs" / "live_server.pid").write_text(str(os.getpid()), encoding="utf-8")
    web.run_app(app, host="127.0.0.1", port=args.port, print=lambda *_: print(
        f"Open http://localhost:{args.port}", flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
