"""VoiceAI Live: say this week's likely answers for one rep ahead of time, so the demo speaks them straight away.

    C:\\Users\\you\\Local\\VoiceAI_TTS\\.venv\\Scripts\\python.exe live\\warm.py
        [--persona "Cara Quill"] [--today 2026-11-09] [--voice phonon:Maeve] [--days 2]

Runs the same questions through the brain as a rep would ask them, the likeliest first (their own answers and their
podcasts for the day and the next, each podcast sentence in its host's voice; the first day's calls: brief, gaps, KPIs,
talking points, a call with each outcome on its checklist, and every mix of outcomes on its first three lines with
"what's left" and the call's end after 0 to 10 minutes; the rest of those stores' sections; the next days' briefs, gaps,
KPIs and talking points; then the brief of every other store they can open) and makes each sentence's audio into the
cache the server reads (Local\\VoiceAI_TTS\\live_cache), in several processes at once. Sentences already there are
skipped, so a second run is quick, and a run stopped part way keeps what it made. Nothing is written to OneDrive.
--dry-run only counts.

Then (10 Nov 2026) every Phonon sentence with a figure in it, made now or before, is heard back by Whisper base.en: when
a figure isn't heard, it is said again with another of Phonon's seeds, up to CHECK_TRIES times in all, and the one with
fewest figures missed is kept (a "0.4%" came out as "Doi 4 per fence" in a podcast). Those still missed are listed.
What has been heard back is kept in live_cache\\checked.json (with each clip's fingerprint), so a later run hears only
sentences new or made again since; the likeliest are heard first, and a run stopped part way keeps what it heard. The
workers run below normal priority. --no-check skips it.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import brain as brain_mod  # noqa: E402
import server  # noqa: E402

FIRST_ASKS = ("what do I need to know", "what's missing", "how am I doing", "give me talking points")
LATER_ASKS = ("what happened last visit", "call sheet", "what are my priorities", "before I go in",
              "product_a at the tills", "core range", "till sales")
OUTCOMES = ("fixed", "agreed", "agreed friday", "refused", "not now")
REP_ASKS = ("hello", "good morning", "can you hear me", "my calls today", "how am I doing", "league table",
            "next store", "help", "who are you", "where does the data come from", "what's my plan for this week",
            "any promotions", "tell me a joke", "end call", "thank you", "goodbye", "I'm in Bannern Rush",
            "the second one", "the first one", "I'm at Banneri Swords", "blah blah", "my calls tomorrow", "till gaps",
            "core range gaps", "good afternoon", "play my podcast", "play tomorrow's podcast")
# The end of a call says how long it took and what was logged: every mix of these on the first END_LINES lines
# (None: not logged), ended after each of END_MINUTES.
END_OUTCOMES = (None, "fixed", "agreed", "agreed friday", "refused", "not now")
END_LINES = 3
END_MINUTES = range(0, 11)


def questions(brain: brain_mod.Brain, persona: str, today: str, days: int) -> list[tuple[str, str | None]]:
    """Every sentence the warm-up conversation says, with the voice it is said in (None: the rep's chosen voice; the
    podcast's hosts have their own), most likely in a demo first: the rep's own answers and podcasts; the first day's
    calls (brief, gaps, KPIs, talking points, a call with each outcome and its end); their other sections; the later
    days' briefs; then every other store's brief."""
    said: list[tuple[str, str | None]] = []
    session = brain.new_session(persona, today)
    rep = brain.rep_of(session)
    start = datetime.fromisoformat(today)

    def heard(turn: dict) -> None:
        parts = turn.get("sentences") or []
        said.extend(zip(parts, turn.get("voices") or [None] * len(parts)))

    def ask(text: str, minutes: int = 0) -> None:
        heard(brain.ask(session, text, start + timedelta(minutes=minutes)))

    for text in REP_ASKS:
        ask(text)
    by_day: list[list[str]] = []
    if rep is not None:
        days_planned = sorted({call["date"] for call in brain.brief["route"] if call["sm"] == rep["sm"]
                               and call["date"] >= today})[:max(1, days)]
        for day in days_planned:
            by_day.append([call["key"] for call in sorted(
                (call for call in brain.brief["route"] if call["sm"] == rep["sm"] and call["date"] == day),
                key=lambda call: int(call["order"]))])
    first = by_day[0] if by_day else []
    for key in first:
        for text in FIRST_ASKS:
            ask(f"{key} {text}")
        ask(f"{key} start call")
        in_call = replace(session, call_outcomes={})
        ask("what's left")
        lines = len(brain.stores[key].get("checklist") or [])
        for number in range(1, min(lines, brain_mod.CHECKLIST_SAID) + 1):
            for outcome in OUTCOMES:
                ask(f"{number} {outcome}")
            ask("what's left")
        # Each mix on a copy of the call just started (the copies' outcomes are their own: nothing leaks between them).
        for mix in itertools.product(END_OUTCOMES, repeat=min(lines, END_LINES)):
            fork = replace(in_call, call_outcomes={})
            for number, outcome in enumerate(mix, 1):
                if outcome:
                    heard(brain.ask(fork, f"{number} {outcome}", start))
            heard(brain.ask(replace(fork, call_outcomes=dict(fork.call_outcomes)), "what's left", start))
            for minutes in END_MINUTES:
                heard(brain.ask(replace(fork, call_outcomes=dict(fork.call_outcomes)), "end call",
                                (in_call.call_started or start) + timedelta(minutes=minutes)))
        ask("end call", 3)
        ask("next store")
    for key in first:
        for text in LATER_ASKS:
            ask(f"{key} {text}")
    later = [key for day in by_day[1:] for key in day]
    for key in later:
        for text in FIRST_ASKS:
            ask(f"{key} {text}")
    for store in brain.stores_of(session):
        if store["key"] not in first and store["key"] not in later:
            ask(f"{store['key']} what do I need to know")
    seen, out = set(), []
    for sentence in said:
        if sentence not in seen:
            seen.add(sentence)
            out.append(sentence)
    return out


def _work(job: tuple[str, str, float, int]) -> float:
    """One sentence into the cache, in a worker process (each loads the engine once)."""
    text, voice_name, speed, threads = job
    global _VOICE
    if _VOICE is None:
        _VOICE = server.Voice(threads)
    started = time.perf_counter()
    _VOICE.wav(text, voice_name, speed)
    return time.perf_counter() - started


_VOICE = None
_EARS = None
CHECK_TRIES = 4


def heard(data: bytes) -> str:
    """What Whisper base.en hears in a sentence's WAV (24 kHz, resampled to its 16 kHz)."""
    import io
    import numpy as np
    import soundfile as sf
    global _EARS
    if _EARS is None:
        from faster_whisper import WhisperModel
        _EARS = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True,
                             download_root=str(server.TTS_HOME / "models" / "whisper"))
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    audio = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio).astype(np.float32)
    segments, _ = _EARS.transcribe(audio, language="en", beam_size=5, without_timestamps=True)
    return " ".join(segment.text.strip() for segment in segments)


def _check(job: tuple[str, str, float, int]) -> tuple[str, str, int, list[str], str, str]:
    """A Phonon sentence with figures, heard back: said again with other seeds while a figure isn't heard, and the
    clearest take kept (spoken.clearest_take). (cache file, its audio's fingerprint, takes made, figures still missed,
    text, voice)"""
    text, voice_name, speed, threads = job
    global _VOICE
    if _VOICE is None:
        _VOICE = server.Voice(threads)
    path = server.CACHE / f"{_VOICE.key(text, voice_name, speed)}.wav"

    def make(attempt: int) -> bytes:
        return _VOICE.wav(text, voice_name, speed)[0] if attempt == 0 else _VOICE.make(text, voice_name, speed, attempt)

    attempt, missed, data, made = server.spoken.clearest_take(text, make, heard, CHECK_TRIES)
    if attempt != made - 1:      # the cache holds the last take made: put the clearest back
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)
    return path.name, fingerprint(data), made, missed, text, voice_name


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _quieter() -> None:
    """Workers run below normal priority, so the laptop stays usable while they work (10 Nov 2026)."""
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS


CHECKED = server.CACHE / "checked.json"     # what has been heard back: {cache file: {"sha", "takes", "missed"}}


def load_checked() -> dict:
    try:
        return json.loads(CHECKED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_checked(record: dict) -> None:
    part = CHECKED.with_suffix(".part")
    part.write_text(json.dumps(record, indent=0), encoding="utf-8")
    part.replace(CHECKED)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persona", default=brain_mod.DEFAULT_PERSONA)
    parser.add_argument("--today", default=datetime.now().date().isoformat())
    parser.add_argument("--voice", default=server.DEFAULT_VOICE)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--days", type=int, default=2, help="days of calls: the first in full, the rest their briefs")
    parser.add_argument("--workers", type=int, default=6, help="processes, each with its own copy of the voice")
    parser.add_argument("--threads", type=int, default=1, help="threads per process")
    parser.add_argument("--dry-run", action="store_true", help="count the sentences and those to make, then stop")
    parser.add_argument("--no-check", action="store_true", help="don't hear back Phonon sentences with figures")
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    brain = brain_mod.Brain()
    sentences = [(text, voice or args.voice) for text, voice in questions(brain, args.persona, args.today, args.days)]
    sentences = list(dict.fromkeys(sentences))
    keyer = server.Voice.__new__(server.Voice)          # only its key(): no engine loaded here
    keyer.lexicon = server.spoken.load_lexicon()
    keyer.spellings = server.spoken.load_spellings()
    todo = [(text, voice) for text, voice in sentences
            if not (server.CACHE / f"{keyer.key(text, voice, args.speed)}.wav").exists()]
    print(f"{args.persona}, {args.today}: {len(sentences)} sentences, {len(todo)} to make, {args.workers} workers",
          flush=True)
    if args.dry_run:
        return 0
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_quieter) as pool:
        jobs = [(text, voice, args.speed, args.threads) for text, voice in todo]
        for done, _ in enumerate(pool.map(_work, jobs, chunksize=1), 1):
            if done % 50 == 0 or done == len(todo):
                rate = (time.perf_counter() - started) / done
                print(f"  {done}/{len(todo)} ({rate:.2f}s each overall, about {rate * (len(todo) - done) / 60:.0f} "
                      f"min left)", flush=True)
        if args.no_check:
            return 0
        record = load_checked()
        checks = []
        for text, voice in sentences:          # the likeliest first
            if not (voice.startswith("phonon:") and server.spoken.figures(text)):
                continue
            path = server.CACHE / f"{keyer.key(text, voice, args.speed)}.wav"
            seen = record.get(path.name)
            if seen and path.exists() and seen.get("sha") == fingerprint(path.read_bytes()):
                continue                       # heard back already, and not made again since
            checks.append((text, voice, args.speed, args.threads))
        if not checks:
            return 0
        print(f"Hearing back {len(checks)} Phonon sentences with figures, likeliest first (a run stopped part way "
              f"keeps what it heard)", flush=True)
        again, still, started = 0, [], time.perf_counter()
        for done, (name, sha, made, missed, text, voice) in enumerate(pool.map(_check, checks, chunksize=2), 1):
            record[name] = {"sha": sha, "takes": made, "missed": missed}
            again += made > 1
            if missed:
                still.append((voice, text, missed))
            if done % 25 == 0 or done == len(checks):
                save_checked(record)
            if done % 50 == 0 or done == len(checks):
                rate = (time.perf_counter() - started) / done
                print(f"  {done}/{len(checks)} heard; {again} said again so far (about "
                      f"{rate * (len(checks) - done) / 60:.0f} min left)", flush=True)
        print(f"{again} said again; {len(still)} with a figure still not heard:", flush=True)
        for voice, text, missed in still:
            print(f"  {voice} {', '.join(missed)}: {text}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
