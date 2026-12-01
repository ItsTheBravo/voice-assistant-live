"""VoiceAI's spoken replies as MP3s (step 3, 8 Nov 2026): each clip's text (tools/spoken.py) spoken by the local
Kokoro engine (tts.py in VOICEAI_TTS_HOME, run by tools/tts_batch.py), cached outside OneDrive, then copied to
data/audio with data/audio/manifest.json, which the app's data build (tools/build_app_data.py) reads.

    py tools\\build_audio.py [--scope brief|sections] [--voice bf_emma] [--workers 4] [--threads 1] [--limit N]
                               [--dry-run]

- Scope "brief" (the default; 3,000 clips take 8 to 15 hours on this laptop): each planned store's brief, every rep's
  four answers and each day of calls. "sections" adds every other section of each planned store.
- A clip is known by the sha256 of [say, voice, speed, kbps, the lexicon entries its text uses, ENGINE]. The cache
  (VOICEAI_TTS_HOME\\cache\\<sha>.mp3, with <sha>.json holding the audio seconds) keeps every clip made, so only new or
  changed texts are spoken; a text under two reps is made once; a changed pronunciation re-makes only the clips that
  use it.
- tools/tts_batch.py runs with the engine's Python, hidden, at below-normal priority but out of Windows' power
  throttling, with --workers worker processes each loading the engine once (--threads onnxruntime threads each,
  THREADS); it logs to VOICEAI_TTS_HOME\\logs\\audio_<yyyymmdd-hhmm>.log. A run that stops can be run again: every
  clip it made is in the cache. Each run that makes clips adds its real-time factor to cache\\runs.jsonl, which
  --dry-run uses for its estimate.
- Then each clip's MP3 is copied to data/audio/<clip name>.mp3 when its bytes differ, MP3s not in this build are
  deleted, and data/audio/manifest.json is written last: {"built", "voice", "clips": {name: {"seconds", "text",
  "sha"}}}. The app offers a clip only when the manifest is newer than the brief and its MP3 is there.
- --limit N builds a fixed sample of N clips (the same N each time; data/audio then holds only those), --dry-run
  counts what a build would make and estimates how long it would take, and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import spoken

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "audio"
BATCH = Path(__file__).resolve().with_name("tts_batch.py")
DEFAULT_TTS_HOME = r"C:\Users\you\Local\VoiceAI_TTS"
# What makes the sound besides the text: bump it when tts.py's normaliser, G2P or model changes, to re-make every clip.
ENGINE = "kokoro-v1.0-fp32+misaki-gb"
VOICE, SPEED, KBPS, WORKERS = "bf_emma", 1.0, 48, 4
# One onnxruntime thread a worker. Measured 8 Nov 2026 at below-normal priority, with other processes using about 8 of
# the 12 logical CPUs: 4 workers x 1 thread took 0.74 s a second of audio, 4 x 3 threads 1.86 (threads waiting on
# each other when preempted). On a quiet laptop more threads may be faster (the engine's README: 0.48-0.61, 4 x 3).
THREADS = 1
SCOPES = {"brief": ("brief",), "sections": spoken.ALL_SECTIONS}
# 4 workers x 3 threads at normal priority: the engine's README (8 Nov 2026), until this laptop has a run of its own.
README_RTF = 0.61
MANIFEST, RUNS = "manifest.json", "runs.jsonl"


@dataclass(frozen=True)
class Clip:
    name: str
    text: str
    say: str
    words: int
    entries: tuple[tuple[str, str], ...]
    sha: str


def tts_home(value: str | Path | None = None) -> Path:
    return Path(value or os.environ.get("VOICEAI_TTS_HOME") or DEFAULT_TTS_HOME)


def clip_hash(say: str, voice: str, speed: float, kbps: int, entries, engine: str = ENGINE) -> str:
    """sha256 of JSON [say, voice, speed, kbps, the lexicon entries used (sorted [word, say] pairs), engine]."""
    pairs = sorted([str(word), str(value)] for word, value in dict(entries).items())
    payload = json.dumps([say, voice, float(speed), int(kbps), pairs, engine], ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def plan(brief: dict, scope: str = "brief", voice: str = VOICE, speed: float = SPEED, kbps: int = KBPS,
         lexicon: dict[str, str] | None = None, limit: int | None = None) -> list[Clip]:
    """The clips of this build, by name. limit: a fixed sample of that many (ordered by a hash of the name, so a
    short run samples every kind of clip and rep, and the same clips each time)."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, not {scope!r}")
    records = spoken.clip_records(brief, sections=SCOPES[scope], store_scope="planned")
    names = sorted(records)
    if limit is not None:
        names = sorted(sorted(names, key=lambda name: hashlib.sha256(name.encode("utf-8")).hexdigest())[:max(0, limit)])
    clips = []
    for name in names:
        record = records[name]
        entries = tuple(spoken.lexicon_entries_for(record["say"], lexicon).items())
        clips.append(Clip(name, record["text"], record["say"], record["words"], entries,
                          clip_hash(record["say"], voice, speed, kbps, entries)))
    return clips


def cached(cache: Path, sha: str) -> bool:
    return (cache / f"{sha}.mp3").is_file() and (cache / f"{sha}.json").is_file()


def jobs_for(clips: list[Clip], cache: Path, voice: str = VOICE, speed: float = SPEED, kbps: int = KBPS) -> list[dict]:
    """One job per distinct text not in the cache (named after its first clip)."""
    jobs: dict[str, dict] = {}
    for clip in clips:
        if clip.sha not in jobs and not cached(cache, clip.sha):
            jobs[clip.sha] = {"sha": clip.sha, "name": clip.name, "say": clip.say, "voice": voice, "speed": speed,
                              "kbps": kbps, "lexicon": dict(clip.entries), "engine": ENGINE,
                              "mp3": str(cache / f"{clip.sha}.mp3"), "meta": str(cache / f"{clip.sha}.json")}
    return list(jobs.values())


def say(line: str) -> None:
    """Print a line at once (the build may run for hours with its output going to a file)."""
    print(line, flush=True)


def _clock(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}" if seconds >= 3600 else \
        f"{seconds // 60}:{seconds % 60:02d}"


class Progress:
    """Shows the batch's progress: every clip while there are few, else every 2% or half a minute."""

    def __init__(self, total: int, out=None):
        self.total, self.out, self.started, self.shown, self.audio = total, out or say, time.monotonic(), 0.0, 0.0

    def clip(self, done: int, seconds: float = 0.0) -> None:
        self.audio += seconds
        now = time.monotonic()
        step = max(1, self.total // 50)
        if done < self.total and self.total > 50 and done % step and now - self.shown < 30:
            return
        self.shown = now
        elapsed = now - self.started
        left = elapsed / done * (self.total - done) if done else 0
        rtf = f", real-time factor {elapsed / self.audio:.2f}" if self.audio else ""
        self.out(f"  {done:,}/{self.total:,} made, {self.audio / 60:.1f} min of audio, {_clock(elapsed)} so far"
                 + (f", about {_clock(left)} to go" if done < self.total else "") + rtf)


def run_batch(jobs: list[dict], workers: int, *, home: Path, log: Path, threads: int = THREADS, out=None) -> dict:
    """Speak the jobs with tools/tts_batch.py under the engine's Python, hidden, at below-normal priority, showing its
    progress. threads: onnxruntime threads a worker (0: the CPUs shared out). Returns {"made", "failed",
    "audio_seconds", "wall_seconds", "stopped"}."""
    out = out or say
    python = home / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        raise SystemExit(f"No engine Python at {python}: set VOICEAI_TTS_HOME to the TTS folder")
    log.parent.mkdir(parents=True, exist_ok=True)
    jobs_file = log.with_suffix(".jobs.jsonl")
    jobs_file.write_text("".join(json.dumps(job, ensure_ascii=False) + "\n" for job in jobs), encoding="utf-8")
    command = [str(python), str(BATCH), "--jobs", str(jobs_file), "--workers", str(workers), "--log", str(log),
               "--home", str(home), "--threads", str(threads)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    env = {**os.environ, "VOICEAI_TTS_HOME": str(home), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    found = {"made": 0, "failed": 0, "audio_seconds": 0.0, "wall_seconds": 0.0, "stopped": ""}
    progress = Progress(len(jobs), out)
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", creationflags=flags, env=env)
    try:
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                if line.strip():
                    out("  " + line.rstrip())
                continue
            if event.get("event") == "clip":
                if event.get("error"):
                    out(f"  failed: {event.get('name')}: {event['error']}")
                progress.clip(event["done"], event.get("seconds") or 0.0)
            elif event.get("event") == "end":
                found.update({key: event[key] for key in ("made", "failed", "audio_seconds", "wall_seconds")})
            elif event.get("event") == "stopped":
                found["stopped"] = event.get("error", "stopped")
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        found["stopped"] = "stopped by hand: run again to carry on (what was made is in the cache)"
    found["wall_seconds"] = found["wall_seconds"] or time.monotonic() - started
    if process.returncode not in (0, 1) and not found["stopped"]:
        found["stopped"] = f"tts_batch.py ended with code {process.returncode}; see {log}"
    return found


def _write_atomic(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def publish(clips: list[Clip], cache: Path, audio: Path, voice: str, built: str | None = None) -> dict:
    """Copy each clip's MP3 from the cache to audio/<clip name>.mp3 when the bytes differ, delete the MP3s not in this
    build, then write audio/manifest.json last. A clip with nothing in the cache is left out (and counted)."""
    audio.mkdir(parents=True, exist_ok=True)
    listed: dict[str, dict] = {}
    copied = unchanged = 0
    missing = []
    for clip in clips:
        mp3, meta = cache / f"{clip.sha}.mp3", cache / f"{clip.sha}.json"
        if not (mp3.is_file() and meta.is_file()):
            missing.append(clip.name)
            continue
        data, target = mp3.read_bytes(), audio / f"{clip.name}.mp3"
        if target.is_file() and target.stat().st_size == len(data) and target.read_bytes() == data:
            unchanged += 1
        else:
            _write_atomic(target, data)
            copied += 1
        seconds = json.loads(meta.read_text(encoding="utf-8"))["seconds"]
        listed[clip.name] = {"seconds": seconds, "text": clip.text, "sha": clip.sha}
    deleted = 0
    for path in [*audio.glob("*.mp3"), *audio.glob("*.part")]:
        if path.suffix == ".part" or path.stem not in listed:
            path.unlink()
            deleted += path.suffix == ".mp3"
    manifest = {"built": built or datetime.now().isoformat(timespec="seconds"), "voice": voice,
                "clips": dict(sorted(listed.items()))}
    _write_atomic(audio / MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"))
    size = sum(path.stat().st_size for path in audio.glob("*.mp3"))
    return {"listed": len(listed), "copied": copied, "unchanged": unchanged, "deleted": deleted, "missing": missing,
            "audio_seconds": sum(item["seconds"] for item in listed.values()), "bytes": size,
            "built": manifest["built"]}


def measured(cache: Path) -> dict:
    """What this laptop has done: audio seconds per word (from the cache's sidecars) and the real-time factor of the
    latest run that made clips (cache/runs.jsonl), for estimates."""
    seconds = words = 0.0
    for meta in cache.glob("*.json"):
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            seconds, words = seconds + float(info["seconds"]), words + float(info["words"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    runs = cache / RUNS
    latest = None
    if runs.is_file():
        for line in runs.read_text(encoding="utf-8").splitlines():
            try:
                latest = json.loads(line)
            except ValueError:
                continue
    return {"seconds_per_word": seconds / words if words else 60 / spoken.WORDS_PER_MINUTE,
            "per_word_from": "the cache" if words else f"{spoken.WORDS_PER_MINUTE} words a minute",
            "rtf": latest["rtf"] if latest else README_RTF,
            "rtf_from": (f"the run of {latest['when']}, {latest['workers']} workers"
                         + (f" x {latest['threads']} threads" if latest.get("threads") else "")) if latest
            else "the engine's README"}


def build(brief: dict, *, scope: str = "brief", voice: str = VOICE, workers: int = WORKERS, threads: int = THREADS,
          limit: int | None = None, dry_run: bool = False, lexicon: dict[str, str] | None = None,
          home: Path | None = None, audio: Path = AUDIO, synthesise=None, out=None) -> dict:
    """Plan the clips, speak the ones not in the cache (synthesise: run_batch, or a stand-in in tests), then publish
    them to audio. Returns the summary."""
    out = out or say
    started = time.monotonic()
    home = home or tts_home()
    cache, logs = home / "cache", home / "logs"
    lexicon = spoken.load_lexicon() if lexicon is None else lexicon
    clips = plan(brief, scope, voice, SPEED, KBPS, lexicon, limit)
    jobs = jobs_for(clips, cache, voice)
    distinct = len({clip.sha for clip in clips})
    kinds = Counter(spoken.clip_kind(clip.name) for clip in clips)
    summary = {"scope": scope, "clips": len(clips), "distinct": distinct, "to_make": len(jobs),
               "reused": distinct - len(jobs), "kinds": dict(kinds),
               "words_to_make": sum(len(job["say"].split()) for job in jobs)}
    out(f"Spoken replies, scope {scope}{f', limit {limit}' if limit is not None else ''}: {len(clips):,} clips, "
        f"{distinct:,} distinct texts; {summary['reused']:,} in the cache, {len(jobs):,} to make")
    if dry_run:
        known = measured(cache)
        audio_seconds = summary["words_to_make"] * known["seconds_per_word"]
        summary.update(estimate_audio_seconds=audio_seconds, estimate_wall_seconds=audio_seconds * known["rtf"],
                       rtf=known["rtf"])
        out(f"  dry run: {summary['words_to_make']:,} words to speak, about {audio_seconds / 60:,.0f} minutes of audio "
            f"({known['seconds_per_word']:.2f} s a word, from {known['per_word_from']}); about "
            f"{_clock(audio_seconds * known['rtf'])} to make at a real-time factor of {known['rtf']:.2f} (from "
            f"{known['rtf_from']}). Nothing written.")
        return summary
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    log = logs / f"audio_{stamp}.log"
    made = {"made": 0, "failed": 0, "audio_seconds": 0.0, "wall_seconds": 0.0, "stopped": ""}
    if jobs:
        cache.mkdir(parents=True, exist_ok=True)
        out(f"  speaking {len(jobs):,} texts with {voice}, {workers} workers; log {log}")
        made = (synthesise or run_batch)(jobs, workers, home=home, log=log, threads=threads, out=out)
        if made["made"] and made["audio_seconds"]:
            run = {"when": datetime.now().isoformat(timespec="seconds"), "made": made["made"], "workers": workers,
                   "threads": threads,
                   "audio_seconds": made["audio_seconds"], "wall_seconds": made["wall_seconds"],
                   "rtf": round(made["wall_seconds"] / made["audio_seconds"], 3)}
            with open(cache / RUNS, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(run) + "\n")
    published = publish(clips, cache, audio, voice)
    summary.update(made=made["made"], failed=made["failed"], stopped=made["stopped"], **published,
                   synth_seconds=made["wall_seconds"], made_audio_seconds=made["audio_seconds"],
                   wall_seconds=time.monotonic() - started, log=str(log) if jobs else "")
    rtf = made["wall_seconds"] / made["audio_seconds"] if made["audio_seconds"] else 0.0
    summary["rtf"] = rtf
    out(f"  made {made['made']:,}, reused {summary['reused']:,}, failed {made['failed']:,}"
        + (f"; STOPPED: {made['stopped']}" if made["stopped"] else ""))
    out(f"  {published['audio_seconds'] / 60:,.1f} minutes of audio in {published['listed']:,} clips; wall time "
        f"{_clock(summary['wall_seconds'])}" + (f"; real-time factor {rtf:.2f} ({_clock(made['wall_seconds'])} to "
                                                 f"make {made['audio_seconds'] / 60:,.1f} minutes)" if rtf else ""))
    out(f"  data/audio: {published['listed']:,} MP3s, {published['bytes'] / 1e6:,.1f} MB (copied "
        f"{published['copied']:,}, unchanged {published['unchanged']:,}, deleted {published['deleted']:,}); "
        f"manifest built {published['built']}"
        + (f"; {len(published['missing']):,} clips left out (not made)" if published["missing"] else ""))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Speak VoiceAI's clips with the local engine and publish them to "
                                                 "data/audio.")
    parser.add_argument("--scope", choices=tuple(SCOPES), default="brief",
                        help="brief (default): store briefs, rep answers and calls; sections: every section too")
    parser.add_argument("--voice", default=VOICE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--threads", type=int, default=THREADS,
                        help="onnxruntime threads a worker (default 1; 0: the CPUs shared out among the workers)")
    parser.add_argument("--limit", type=int, help="a fixed sample of this many clips")
    parser.add_argument("--dry-run", action="store_true", help="count and estimate; write nothing")
    args = parser.parse_args(argv)
    summary = build(spoken.load_brief(), scope=args.scope, voice=args.voice, workers=max(1, args.workers),
                    threads=max(0, args.threads), limit=args.limit, dry_run=args.dry_run)
    return 1 if summary.get("failed") or summary.get("stopped") else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
