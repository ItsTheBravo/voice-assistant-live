# VoiceAI Daily written by a language model: tried 10 Nov 2026, not used

`podcast_writer.py` (with its tests, `test_podcast_writer.py`) was built in the VoiceAI project's `tools` folder on
10 Nov 2026 and moved here the same day, not used. It ran Phi-3.5-mini-instruct (MIT licence; the processor version,
2.7 GB, in `..\models\Phi-3.5-mini-instruct-onnx`) through ONNX Runtime GenAI 0.19.0 on the laptop's processor, so
nothing left the laptop and no Copilot Credits were needed. The plan agreed on 7 Nov 2026 was an AI-written podcast
script checked against the brief; the product owner's research document (*Field Rep Voice Agent PoC*) recommends an AI
scriptwriter for the two hosts.

## What was tried

1. **The whole episode rewritten as a conversation**, refused unless it kept every figure, store, product and name of
   the fixed episode and added no judgement. Six tries (two runs of three), about 6 to 7 minutes each (1.2 to 1.6
   word pieces a second). All six were refused: figures left out (500, 6, 7, €21, €65), "concern", "hopefully" and
   "best" added, and meanings changed while the figures were kept: "€28 a month at stake" became "costs €28 a
   month"; "your seventh call" became "our first stop"; "Nothing agreed at earlier visits is due today" became
   "nothing we discussed during previous visits is final today". Checks on figures and names can't catch every change
   of meaning.
2. **Only the hosts' hand-over questions**, every fixed line word for word; a question kept only with no figure, no
   name and no judgement. Two tries, about 3 minutes each: 14 offered each time, 4 and 3 kept (most named a store
   despite the instructions). The ones kept were safe but read badly ("What is the concluding statement from Sam to
   Cara?"; "What is the overall goal for today's sales calls?" before the league table).

## Conclusion

A model small enough for this laptop is either unfaithful (whole rewrite) or awkward (hand-overs). The fixed episode
stays. A bigger model (on a server with a graphics card, or Azure OpenAI in the tenant, which would need a decision on
sending the brief's figures there) might do better, with the same checks. Hand-over questions written once by a person
(no AI) would give the conversational feel with the exact wording kept.

To run it again (it expects to sit in the project's `tools` folder, next to `podcast.py`):

    <voice venv python> tools\podcast_writer.py --rep "Cara Quill" --day 2026-11-09 --model <model folder>

The voice venv needs `onnxruntime-genai` (uninstalled again on 10 Nov 2026).
