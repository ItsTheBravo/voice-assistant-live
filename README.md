# Offline voice assistant for field reps

A hands-free voice assistant that runs entirely on a laptop: it listens, understands, answers from a fixed set of rules and speaks the answer, with no cloud speech service and no AI writing the answers. This is an anonymised copy of a real work proof of concept: client, retailer, product and rep names are placeholders, and there is no real data, recordings or models.

![Offline voice pipeline](docs/architecture.svg)

## Approach

- **Hearing** (`live/hearing.py`, `live/server.py`): the browser streams the microphone to a local server on 127.0.0.1. Silero VAD tells speech from noise and decides when a sentence starts and ends. Speech is turned into text with Whisper on the CPU (a tiny model first, accepted when its words match an answer, otherwise a base model), and the server drops coughs, clicks and words made up from noise.
- **Brain** (`live/brain.py`): tidies what was heard (wake words, filler words, repeats), then answers with the same fixed rules as the text and app versions (`tools/agent_replies.py`, `tools/store_lookup.py`), so a figure is never rephrased. A rep can run a visit by voice: start a call, log outcomes by line number ("2 agreed Friday"), ask what is left, end the call. If a request is ambiguous it asks instead of guessing.
- **Speaking** (`tts/`): Kokoro-82M through ONNX Runtime on the CPU, with a text normaliser (money, dates, percentages, codes), a British G2P and an Irish pronunciation lexicon, answered sentence by sentence so the first words play while the rest is made.
- **Podcast** (`tools/podcast.py`, `live/make_podcast.py`): a two-host daily summary of each rep's day, written from the same figures and rules, with fixed text and scripted hand-offs between the hosts. `docs/podcast_writer_experiment.md` records why a small language model was tried for the script and rejected: its checks caught it changing meanings while keeping the figures.
- **Privacy:** nothing leaves the laptop. The server listens on localhost only.

## How to run

```powershell
py -m pip install pytest numpy soundfile aiohttp
py -m pytest -q
```

A full run needs the models, which are not included: set up `tts/` with `tts\setup.ps1` (Kokoro, plus its own virtual environment), install `faster-whisper` and Silero VAD, point `VOICEAI_TTS_HOME` at the `tts` folder, and provide your own weekly extract (`data/brief.json`) built with the rep assistant (see the `rep-brief-agent` repo). Then `live\start_live.ps1` starts the server and opens the page.

## Guardrails

- No AI writes the answers; every reply comes from fixed templates and a deterministic lookup.
- Speech recognition, rules and voice all run locally; no audio or text is sent anywhere.
- No recordings, models, extracts or caches are committed (`.gitignore`).
- Audio is not kept unless you opt in; see [docs/DATA_PROTECTION.md](docs/DATA_PROTECTION.md).

## What it proves

A complete offline speech pipeline (voice activity detection, speech recognition, deterministic answers, neural text-to-speech and streaming playback) with tests, built around exactness rather than generation.

## Tests

![The page after an answer, with suggestion chips](docs/img/live-03-answer-with-chips.png)

**Browser tests (Playwright).** `tests/test_live_page_e2e.py` runs the page's real JavaScript in a real browser with the server replaced by a scripted WebSocket (`route_web_socket`), so each test pushes exactly the messages the real server sends and checks what the page does: connecting and saying hello, hearing then thinking then answering, suggestion chips, typed questions, a cough being dropped, unclear speech asking again, losing and regaining the server, and switching rep. No microphone, models or data are needed. The same approach covers the grounded-answer-demo web page.


484 tests pass in this copy and 164 are skipped because they need the private weekly extract or were written against real names (listed in `tests/needs_private_inputs.txt`).
