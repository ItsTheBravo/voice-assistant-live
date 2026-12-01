"""VoiceAI Daily as an MP3 for one rep and day, for sharing or playing on a phone (outside OneDrive).

    C:\\Users\\you\\Local\\VoiceAI_TTS\\.venv\\Scripts\\python.exe live\\make_podcast.py
        [--persona "Cara Quill"] [--day 2026-11-09]

Writes "VoiceAI Daily - <rep> - <day>.mp3" and its transcript (.md) to Local\\VoiceAI_TTS\\podcasts. The episode is the
one VoiceAI Live plays ("play my podcast"): tools/podcast.py's script, each sentence in its host's voice, from the
same cache (Local\\VoiceAI_TTS\\live_cache), with the pauses the page leaves (a short breath between sentences, a
longer one when the other host takes over).
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import brain as brain_mod  # noqa: E402
import server  # noqa: E402

OUT = server.TTS_HOME / "podcasts"
BREATH, HANDOVER = 0.06, 0.32       # seconds of quiet between sentences, and when the other host takes over (live.js)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persona", default=brain_mod.DEFAULT_PERSONA)
    parser.add_argument("--day", default=datetime.now().date().isoformat())
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--kbps", type=int, default=64)
    args = parser.parse_args()
    brain = brain_mod.Brain()
    session = brain.new_session(args.persona, args.day)
    turn = brain.ask(session, "play my podcast", datetime.fromisoformat(args.day))
    if turn.get("status") != "podcast":
        print(turn.get("speech") or "No podcast for that sign-in.")
        return 1
    voice = server.Voice(args.threads)
    started = time.perf_counter()
    pieces: list[np.ndarray] = []
    rate = 24000
    made = 0
    for index, (text, voice_name, host) in enumerate(zip(turn["sentences"], turn["voices"], turn["hosts"])):
        data, new = voice.wav(text, voice_name, args.speed)
        made += new
        audio, rate = sf.read(io.BytesIO(data), dtype="float32")
        if index:
            gap = HANDOVER if host != turn["hosts"][index - 1] else BREATH
            pieces.append(np.zeros(int(rate * gap), dtype=np.float32))
        pieces.append(audio)
    episode = np.concatenate(pieces)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"VoiceAI Daily - {args.persona} - {args.day}"
    (OUT / f"{stem}.mp3").write_bytes(voice.tts.encode_mp3(episode, rate, kbps=args.kbps))
    (OUT / f"{stem}.md").write_text(turn["reply"] + "\n", encoding="utf-8")
    seconds = len(episode) / rate
    print(f"{OUT / (stem + '.mp3')}: {int(seconds // 60)}:{int(seconds % 60):02d}, {len(turn['sentences'])} sentences "
          f"({made} made now), {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
