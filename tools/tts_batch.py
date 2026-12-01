"""Speak VoiceAI clips with the local Kokoro engine (step 3, 8 Nov 2026). tools/build_audio.py runs this with the
engine's own Python (VOICEAI_TTS_HOME\\.venv\\Scripts\\python.exe), hidden, at below-normal priority:

    python tts_batch.py --jobs <jobs.jsonl> --workers 4 --log <audio_yyyymmdd-hhmm.log>

Each job (one JSON object a line) is a distinct text to speak: {"sha", "name", "say", "voice", "speed", "kbps",
"lexicon", "engine", "mp3", "meta"}. Each worker process loads the engine once (tts.py, imported from
VOICEAI_TTS_HOME), then for each job calls tts.synthesise(say, voice, ..., lexicon=<the job's entries>,
use_default_lexicon=False) with the engine's normaliser on, writes the MP3 to a temporary name and renames it, then
writes the sidecar <sha>.json (audio seconds, words, how it was made) the same way. A job whose MP3 and sidecar are
both there is skipped, so a run that stops can be run again. Progress goes to stdout as one JSON object a line
({"event": "start" | "clip" | "end", ...}) and to the log. Plain Python 3.12, no project imports.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

DEFAULT_HOME = r"C:\Users\you\Local\VoiceAI_TTS"
MODEL = "fp32"
_WORKER: dict = {}


def tts_home(value: str | Path | None = None) -> Path:
    return Path(value or os.environ.get("VOICEAI_TTS_HOME") or DEFAULT_HOME)


def full_speed() -> bool:
    """Opt this process out of Windows power throttling (EcoQoS, "efficiency mode"). It keeps its below-normal
    priority, so the user's own work still comes first, but runs at full clock speed when it runs. On 8 Nov 2026 the
    hidden below-normal workers were throttled about two minutes into a run: from 2.2 seconds to make a second of
    audio each, to 16 to 26. Per process; it ends with the process. False where it can't be set."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    state = State(1, 0x1, 0)   # version 1; PROCESS_POWER_THROTTLING_EXECUTION_SPEED; off
    return bool(kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4,   # ProcessPowerThrottling
                                               ctypes.byref(state), ctypes.sizeof(state)))


def load_engine(home: str | Path, model: str = MODEL, threads: int | None = None, spinning: bool = True):
    """tts.py from the engine's folder, with Kokoro loaded once for this process."""
    home = str(home)
    if home not in sys.path:
        sys.path.insert(0, home)
    import tts
    tts.get_engine(model, threads, spinning)
    return tts


def is_done(job: dict) -> bool:
    return Path(job["mp3"]).is_file() and Path(job["meta"]).is_file()


def write_json(path: Path, value: dict) -> None:
    """Write JSON under a temporary name, then rename it into place."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path)


def make_clip(job: dict, tts, model: str = MODEL, threads: int | None = None, spinning: bool = True) -> dict:
    """Speak one job into its MP3 and sidecar (each written under a temporary name, then renamed)."""
    mp3, meta = Path(job["mp3"]), Path(job["meta"])
    mp3.parent.mkdir(parents=True, exist_ok=True)
    part = mp3.with_name(f"{mp3.stem}.{os.getpid()}.part.mp3")
    try:
        result = tts.synthesise(job["say"], job["voice"], part, speed=job["speed"], lexicon=job["lexicon"],
                                use_default_lexicon=False, kbps=job["kbps"], model=model, threads=threads,
                                allow_spinning=spinning)
        os.replace(part, mp3)
    finally:
        if part.exists():
            part.unlink()
    info = {"sha": job["sha"], "seconds": round(result.audio_seconds, 3), "words": len(job["say"].split()),
            "synth_seconds": round(result.synth_seconds, 3), "bytes": result.mp3_bytes, "voice": job["voice"],
            "speed": job["speed"], "kbps": job["kbps"], "engine": job["engine"], "lexicon": job["lexicon"],
            "made": datetime.now().isoformat(timespec="seconds"), "say": job["say"]}
    write_json(meta, info)
    return {"sha": job["sha"], "name": job.get("name", ""), "seconds": info["seconds"],
            "synth_seconds": info["synth_seconds"], "bytes": info["bytes"]}


def _safe(job: dict, tts, model: str, threads: int | None, spinning: bool) -> dict:
    try:
        return make_clip(job, tts, model, threads, spinning)
    except Exception as problem:   # one bad clip mustn't stop the batch; build_audio reports it
        return {"sha": job["sha"], "name": job.get("name", ""), "error": f"{type(problem).__name__}: {problem}",
                "trace": traceback.format_exc()}


def _start_worker(home: str, model: str, threads: int | None, spinning: bool) -> None:
    for stream in ("stdout", "stderr"):   # in case a worker has none
        if getattr(sys, stream) is None:
            setattr(sys, stream, open(os.devnull, "w", encoding="utf-8"))
    full_speed()
    _WORKER.update(tts=load_engine(home, model, threads, spinning), model=model, threads=threads, spinning=spinning)


def _work(job: dict) -> dict:
    return _safe(job, _WORKER["tts"], _WORKER["model"], _WORKER["threads"], _WORKER["spinning"])


def results(todo: list[dict], workers: int, home: str | Path, model: str = MODEL, threads: int | None = None,
            spinning: bool = True, tts=None):
    """Each job's result as it finishes: in this process (workers 1, or tts given), or in a pool of worker processes,
    each loading the engine once. Started hidden (build_audio uses CREATE_NO_WINDOW), the workers share that hidden
    console: none opens a window (checked 8 Nov 2026; workers under the venv's pythonw.exe hang instead)."""
    if not todo:
        return
    if workers <= 1 or tts is not None:
        engine = tts or load_engine(home, model, threads, spinning)
        for job in todo:
            yield _safe(job, engine, model, threads, spinning)
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, len(todo)), initializer=_start_worker,
                      initargs=(str(home), model, threads, spinning)) as pool:
        yield from pool.imap_unordered(_work, todo)


class Log:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, text: str) -> None:
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")


def emit(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


def run(jobs: list[dict], workers: int, home: str | Path, *, model: str = MODEL, threads: int | None = None,
        log: Log | None = None, report=emit, tts=None) -> int:
    """Make every job not already made; report each clip as it finishes. 0 if all were made, else 1."""
    log = log or Log(None)
    spinning = workers <= 1   # idle-thread spinning off when worker processes share the CPU (VoiceAI_TTS README)
    todo = [job for job in jobs if not is_done(job)]
    report({"event": "start", "jobs": len(jobs), "todo": len(todo), "workers": workers, "threads": threads})
    log.write(f"start: {len(jobs)} jobs, {len(todo)} to make, {workers} workers x {threads or 'auto'} threads, "
              f"model {model}, engine {home}")
    started, made, failed, audio = time.perf_counter(), 0, 0, 0.0
    for done, result in enumerate(results(todo, workers, home, model, threads, spinning, tts), start=1):
        if result.get("error"):
            failed += 1
            log.write(f"FAILED {result['sha']} {result['name']}: {result['error']}\n{result.get('trace', '')}")
        else:
            made += 1
            audio += result["seconds"]
            log.write(f"made {result['sha'][:16]} {result['name']}: {result['seconds']:.1f} s of audio, "
                      f"{result['synth_seconds']:.1f} s to make")
        report({"event": "clip", "done": done, "todo": len(todo), **{k: v for k, v in result.items() if k != "trace"}})
    wall = time.perf_counter() - started
    report({"event": "end", "made": made, "failed": failed, "audio_seconds": round(audio, 3),
            "wall_seconds": round(wall, 3)})
    log.write(f"end: {made} made, {failed} failed, {audio:.0f} s of audio in {wall:.0f} s")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Speak VoiceAI clips with the local Kokoro engine.")
    parser.add_argument("--jobs", required=True, help="the jobs file (JSON lines)")
    parser.add_argument("--workers", type=int, default=4, help="worker processes, each loading the engine once")
    parser.add_argument("--threads", type=int, default=0, help="onnxruntime threads a worker (0: CPUs / workers)")
    parser.add_argument("--log", help="append progress to this file")
    parser.add_argument("--home", help="the engine's folder (default VOICEAI_TTS_HOME)")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args(argv)
    jobs = [json.loads(line) for line in Path(args.jobs).read_text(encoding="utf-8").splitlines() if line.strip()]
    workers = max(1, args.workers)
    threads = args.threads or max(1, (os.cpu_count() or 4) // workers)
    log = Log(args.log)
    log.write(f"power throttling off: {full_speed()} (each worker turns it off too)")
    try:
        return run(jobs, workers, tts_home(args.home), model=args.model, threads=threads, log=log)
    except Exception as problem:
        log.write(f"STOPPED: {type(problem).__name__}: {problem}\n{traceback.format_exc()}")
        emit({"event": "stopped", "error": f"{type(problem).__name__}: {problem}"})
        return 2


if __name__ == "__main__":
    sys.exit(main())
