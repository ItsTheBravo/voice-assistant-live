# Data protection notes for the voice assistant

Working notes, not legal advice. For the wider reasoning (data map, DPIA screening, EU AI Act reading) see the
`rep-brief-agent` repository's `docs/ASSISTANT_GOVERNANCE_CHECKLIST.md`; the same rules apply to the answers this assistant gives.

## What happens to audio and text

- Microphone audio is streamed from the browser to a server on **127.0.0.1 only**. Voice activity detection, speech
  recognition (Whisper on the CPU) and speech synthesis (Kokoro) all run on the same laptop. No cloud speech service is used.
- **Audio is not kept by default.** The start script has an opt-in `-KeepAudio` switch for diagnosing hearing problems; when it
  is off no audio is written to disk.
- No data is sent to an AI model provider: answers come from fixed templates and a deterministic lookup, not from a model.
- Synthesised sentences are cached on disk by a hash of the text, voice and speed (`live_cache`). The cache holds spoken
  answers, which can include a rep's first name and store names. It is git-ignored and should be cleared if the laptop is
  shared.

## Points to decide before wider use

1. Whether a proof of concept on a laptop needs the same documentation as a deployed service (it processes real route data
   once a real extract is loaded).
2. Cache retention: clear `live_cache` on a schedule, or disable it.
3. Staff notice: if the assistant is used in front of store staff, speech from non-users could be captured by the microphone
   (the voice activity detection and echo cancellation reduce this but do not remove it).
4. Podcast episodes name the rep and the day's stores; treat the output files as personal data.
