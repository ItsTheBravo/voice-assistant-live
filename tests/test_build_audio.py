"""The audio build (step 3, 8 Nov 2026; tools/build_audio.py and tools/tts_batch.py), with stand-ins for the engine
(no Kokoro): each clip is known by what it says and how; a text is made once and kept in the cache; MP3s are copied to
data/audio only when their bytes differ; clips not in the build are deleted; the manifest is written last, in the form
the app's data build reads; the engine runs hidden at below-normal priority; the batch writes each clip and its sidecar
under temporary names, logs, and carries on where a stopped run left off."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import build_app_data
import build_audio
import spoken
import tts_batch
from test_spoken import REPA, REPB, REPC, REPD, mini  # noqa: F401  (mini: the small brief, a fixture)


class FakeBatch:
    """Stands in for build_audio.run_batch: for each job, an MP3 (bytes from its hash) and the sidecar tts_batch
    writes, 0.4 s of audio a word. fail: texts containing this aren't made."""

    def __init__(self, fail: str = ""):
        self.calls: list[list[dict]] = []
        self.fail = fail

    def __call__(self, jobs, workers, *, home, log, threads=0, out=print):
        self.calls.append(list(jobs))
        made, audio = 0, 0.0
        for job in jobs:
            if self.fail and self.fail in job["say"]:
                continue
            seconds = 0.4 * len(job["say"].split())
            Path(job["mp3"]).write_bytes(b"ID3" + job["sha"].encode())
            Path(job["meta"]).write_text(json.dumps({"sha": job["sha"], "seconds": seconds,
                                                     "words": len(job["say"].split())}), encoding="utf-8")
            made, audio = made + 1, audio + seconds
        return {"made": made, "failed": len(jobs) - made, "audio_seconds": audio, "wall_seconds": audio * 0.6,
                "stopped": ""}


@pytest.fixture
def lexicon():
    return spoken.load_lexicon()


def build(brief, tmp_path, batch, **options):
    options.setdefault("lexicon", spoken.load_lexicon())
    return build_audio.build(brief, home=tmp_path / "tts", audio=tmp_path / "audio", synthesise=batch,
                             out=options.pop("out", lambda line: None), **options)


def names_of(login: str, *whats: str) -> set[str]:
    return {spoken.clip_name(login, what) for what in whats}


ANSWERS = tuple(f"rep-{answer}" for answer in spoken.REP_ANSWERS)


# ---- what a clip is known by --------------------------------------------------------------------------------------------
def test_the_hash_changes_with_the_text_voice_and_a_pronunciation_it_uses(mini, lexicon):
    base = build_audio.clip_hash("Banneri Naas.", "bf_emma", 1.0, 48, {"Naas": "/nˈAs/"})
    assert base == build_audio.clip_hash("Banneri Naas.", "bf_emma", 1.0, 48, {"Naas": "/nˈAs/"})
    assert len(base) == 64 and int(base, 16) >= 0
    for changed in (("Banneri Naas!", "bf_emma", 1.0, 48, {"Naas": "/nˈAs/"}),
                    ("Banneri Naas.", "bm_george", 1.0, 48, {"Naas": "/nˈAs/"}),
                    ("Banneri Naas.", "bf_emma", 1.1, 48, {"Naas": "/nˈAs/"}),
                    ("Banneri Naas.", "bf_emma", 1.0, 64, {"Naas": "/nˈAs/"}),
                    ("Banneri Naas.", "bf_emma", 1.0, 48, {"Naas": "Nace"}),
                    ("Banneri Naas.", "bf_emma", 1.0, 48, {})):
        assert build_audio.clip_hash(*changed) != base, changed
    assert build_audio.clip_hash("Banneri Naas.", "bf_emma", 1.0, 48, {"Naas": "/nˈAs/"}, engine="another") != base
    # Through the plan: changing a pronunciation re-keys exactly the clips whose text uses it; one no clip uses, none.
    first = {clip.name: clip.sha for clip in build_audio.plan(mini, lexicon=lexicon)}
    texts = spoken.clip_texts(mini, sections=("brief",))
    moved = {clip.name: clip.sha for clip in build_audio.plan(mini, lexicon={**lexicon, "Ardee": "/ɑːdˈiː ː/"})}
    assert {name for name in first if first[name] != moved[name]} == {n for n, text in texts.items() if "Ardee" in text}
    assert len({n for n, text in texts.items() if "Ardee" in text}) == 3     # the brief under both reps, Cara's calls
    unused = {clip.name: clip.sha for clip in build_audio.plan(mini, lexicon={**lexicon, "Youghal": "Yawl"})}
    assert unused == first


def test_each_clip_carries_the_pronunciations_its_text_uses(mini, lexicon):
    clips = {clip.name: clip for clip in build_audio.plan(mini, lexicon=lexicon)}
    ardee = clips[spoken.clip_name(REPA, "sto2071-brief")]
    assert dict(ardee.entries) == {"Ardee": lexicon["Ardee"], "Bannerc": "Birche"}
    assert ardee.say == ardee.text == spoken.clip_texts(mini)[ardee.name]
    cobh = clips[spoken.clip_name(REPD, "sto300-brief")]
    assert dict(cobh.entries) == {"Cobh": "/kˈQv/"}
    jobs = build_audio.jobs_for(list(clips.values()), Path("cache"))
    assert {job["sha"] for job in jobs} == {clip.sha for clip in clips.values()}   # one job per distinct text
    job = next(job for job in jobs if job["sha"] == ardee.sha)
    assert job["lexicon"] == dict(ardee.entries) and job["engine"] == build_audio.ENGINE
    assert (job["voice"], job["speed"], job["kbps"]) == ("bf_emma", 1.0, 48)
    assert job["mp3"] == str(Path("cache") / f"{ardee.sha}.mp3") and job["meta"] == str(Path("cache") / f"{ardee.sha}.json")


# ---- which clips -------------------------------------------------------------------------------------------------------
def test_scope_brief_is_the_briefs_answers_and_calls_and_sections_adds_the_rest(mini):
    brief = {clip.name for clip in build_audio.plan(mini, lexicon={})}
    assert brief == (names_of(REPA, "sto2071-brief", "sto100-brief", "route-20261109", *ANSWERS)
                     | names_of(REPC, "sto2071-brief", "new40-brief", "route-20261110", *ANSWERS)
                     | names_of(REPB, *ANSWERS) | names_of(REPD, "sto300-brief", *ANSWERS))
    every = {clip.name for clip in build_audio.plan(mini, "sections", lexicon={})}
    assert brief < every and every == set(spoken.clip_texts(mini))
    assert {spoken.clip_kind(name) for name in every - brief} == set(spoken.ALL_SECTIONS) - {"brief"}
    for name in every:
        assert build_app_data.servable_clip(name), name
    with pytest.raises(ValueError):
        build_audio.plan(mini, "podcasts", lexicon={})


def test_limit_takes_the_same_sample_each_time(mini):
    every = [clip.name for clip in build_audio.plan(mini, lexicon={})]
    sample = [clip.name for clip in build_audio.plan(mini, lexicon={}, limit=5)]
    assert len(sample) == 5 and sample == sorted(sample) and set(sample) < set(every)
    assert sample == [clip.name for clip in build_audio.plan(mini, lexicon={}, limit=5)]
    assert build_audio.plan(mini, lexicon={}, limit=0) == []
    assert len(build_audio.plan(mini, lexicon={}, limit=999)) == len(every)


# ---- making, reusing, publishing ----------------------------------------------------------------------------------------
def test_a_text_is_made_once_and_then_reused(mini, tmp_path, lexicon):
    batch = FakeBatch()
    clips = build_audio.plan(mini, lexicon=lexicon)
    shas = {clip.sha for clip in clips}
    ardee = [clip for clip in clips if clip.name.endswith("-sto2071-brief")]
    assert len(ardee) == 2 and len({clip.sha for clip in ardee}) == 1        # the moved store, under both reps
    first = build(mini, tmp_path, batch)
    assert len(batch.calls) == 1 and sorted(job["sha"] for job in batch.calls[0]) == sorted(shas)
    assert (first["clips"], first["distinct"], first["made"], first["reused"]) == (len(clips), len(shas), len(shas), 0)
    assert first["listed"] == first["copied"] == len(clips) and first["deleted"] == 0
    assert (tmp_path / "audio" / f"{ardee[0].name}.mp3").read_bytes() == (tmp_path / "audio" / f"{ardee[1].name}.mp3"
                                                                          ).read_bytes()
    second = build(mini, tmp_path, batch)
    assert len(batch.calls) == 1                                               # nothing to make: the engine isn't run
    assert (second["made"], second["reused"], second["copied"], second["unchanged"]) == (0, len(shas), 0, len(clips))
    # A clip made again (different bytes in the cache) is copied again; the rest are left alone.
    remade = tmp_path / "tts" / "cache" / f"{ardee[0].sha}.mp3"
    remade.write_bytes(b"ID3 made again")
    third = build(mini, tmp_path, batch)
    assert (third["copied"], third["unchanged"]) == (2, len(clips) - 2)
    assert (tmp_path / "audio" / f"{ardee[1].name}.mp3").read_bytes() == b"ID3 made again"


def test_only_this_builds_clips_stay_in_data_audio(mini, tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "audio-someone-who-left-sto1-brief.mp3").write_bytes(b"old")
    (audio / "audio-cara-quill-example-com-sto1-brief.mp3.part").write_bytes(b"half written")
    (audio / "README.txt").write_text("not a clip", encoding="utf-8")
    summary = build(mini, tmp_path, FakeBatch())
    assert not (audio / "audio-someone-who-left-sto1-brief.mp3").exists() and not list(audio.glob("*.part"))
    assert (audio / "README.txt").exists() and summary["deleted"] == 1
    narrower = build(mini, tmp_path, FakeBatch(), limit=3)
    assert len(list(audio.glob("*.mp3"))) == 3 == narrower["listed"] and narrower["deleted"] == summary["listed"] - 3
    assert set(json.loads((audio / "manifest.json").read_text(encoding="utf-8"))["clips"]) == {
        path.stem for path in audio.glob("*.mp3")}


def test_the_manifest_is_written_last_in_the_form_the_app_reads(mini, tmp_path, monkeypatch):
    written = []
    write = build_audio._write_atomic
    monkeypatch.setattr(build_audio, "_write_atomic", lambda path, data: (written.append(path.name), write(path, data)))
    summary = build(mini, tmp_path, FakeBatch())
    assert written[-1] == "manifest.json" and written.count("manifest.json") == 1
    assert len(written) == summary["copied"] + 1
    audio = tmp_path / "audio"
    manifest = json.loads((audio / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"built", "voice", "clips"} and manifest["voice"] == "bf_emma"
    assert manifest["built"] > mini["build"]["Built At"] and manifest["built"] == summary["built"]
    clips = {clip.name: clip for clip in build_audio.plan(mini, lexicon=spoken.load_lexicon())}
    assert set(manifest["clips"]) == set(clips) == {path.stem for path in audio.glob("*.mp3")}
    for name, item in manifest["clips"].items():
        assert set(item) == {"seconds", "text", "sha"}, name
        assert (item["text"], item["sha"]) == (clips[name].text, clips[name].sha)
        assert item["seconds"] == pytest.approx(0.4 * len(clips[name].say.split()))
    assert summary["audio_seconds"] == pytest.approx(sum(item["seconds"] for item in manifest["clips"].values()))
    # What the app's data build reads: every clip, since the manifest is newer than the brief and each MP3 is there.
    found, note = build_app_data.read_clips(audio, mini["build"]["Built At"])
    assert found == set(clips), note


def test_a_clip_that_wasnt_made_is_left_out(mini, tmp_path):
    lines = []
    summary = build(mini, tmp_path, FakeBatch(fail="Not set up in field system"), out=lines.append)
    missing = spoken.clip_name(REPC, "new40-brief")
    assert summary["failed"] == 1 and summary["missing"] == [missing]
    manifest = json.loads((tmp_path / "audio" / "manifest.json").read_text(encoding="utf-8"))
    assert missing not in manifest["clips"] and not (tmp_path / "audio" / f"{missing}.mp3").exists()
    assert any("1 clips left out" in line for line in lines)


def test_a_dry_run_counts_and_writes_nothing(mini, tmp_path):
    batch, lines = FakeBatch(), []
    summary = build(mini, tmp_path, batch, dry_run=True, out=lines.append)
    clips = build_audio.plan(mini, lexicon=spoken.load_lexicon())
    assert not batch.calls and not (tmp_path / "audio").exists() and not (tmp_path / "tts").exists()
    assert (summary["clips"], summary["distinct"], summary["to_make"]) == (len(clips), len({c.sha for c in clips}),
                                                                          len({c.sha for c in clips}))
    assert summary["words_to_make"] == sum(len(c.say.split()) for c in {c.sha: c for c in clips}.values())
    assert summary["rtf"] == build_audio.README_RTF and "Nothing written" in lines[-1]
    build(mini, tmp_path, FakeBatch())
    again = build(mini, tmp_path, FakeBatch(), dry_run=True)
    assert again["to_make"] == 0 and again["reused"] == again["distinct"]
    runs = (tmp_path / "tts" / "cache" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(runs) == 1 and json.loads(runs[0])["rtf"] == pytest.approx(0.6)
    assert build_audio.measured(tmp_path / "tts" / "cache")["seconds_per_word"] == pytest.approx(0.4)


def test_the_command_line(monkeypatch, mini):
    seen = {}
    monkeypatch.setattr(spoken, "load_brief", lambda: mini)
    monkeypatch.setattr(build_audio, "build", lambda brief, **options: seen.update(brief=brief, **options) or {})
    assert build_audio.main([]) == 0
    assert seen == {"brief": mini, "scope": "brief", "voice": "bf_emma", "workers": 4, "threads": 1, "limit": None,
                    "dry_run": False}
    build_audio.main(["--scope", "sections", "--voice", "bm_george", "--workers", "2", "--threads", "1", "--limit", "40",
                      "--dry-run"])
    assert (seen["scope"], seen["voice"], seen["workers"], seen["threads"], seen["limit"], seen["dry_run"]) == (
        "sections", "bm_george", 2, 1, 40, True)
    monkeypatch.setattr(build_audio, "build", lambda brief, **options: {"failed": 1})
    assert build_audio.main([]) == 1


# ---- running the engine -------------------------------------------------------------------------------------------------
def test_the_engine_runs_hidden_at_below_normal_priority(tmp_path, monkeypatch):
    home = tmp_path / "tts"
    (home / ".venv" / "Scripts").mkdir(parents=True)
    (home / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    seen = {}

    class Popen:
        def __init__(self, command, **options):
            seen.update(command=command, **options)
            events = [{"event": "start", "jobs": 2, "todo": 2}, "a warning from onnxruntime",
                      {"event": "clip", "done": 1, "todo": 2, "sha": "a", "name": "audio-x-a", "seconds": 10.0},
                      {"event": "clip", "done": 2, "todo": 2, "sha": "b", "name": "audio-x-b", "error": "ValueError: no"},
                      {"event": "end", "made": 1, "failed": 1, "audio_seconds": 10.0, "wall_seconds": 6.0}]
            self.stdout = iter((json.dumps(e) if isinstance(e, dict) else e) + "\n" for e in events)
            self.returncode = 1

        def wait(self):
            return self.returncode

    monkeypatch.setattr(build_audio.subprocess, "Popen", Popen)
    jobs = [{"sha": "a", "say": "One."}, {"sha": "b", "say": "Two."}]
    lines = []
    found = build_audio.run_batch(jobs, 4, home=home, log=tmp_path / "logs" / "audio_20261108-1200.log", threads=1,
                                  out=lines.append)
    assert found == {"made": 1, "failed": 1, "audio_seconds": 10.0, "wall_seconds": 6.0, "stopped": ""}
    command = seen["command"]
    assert command[:2] == [str(home / ".venv" / "Scripts" / "python.exe"), str(build_audio.BATCH)]
    assert command[command.index("--workers") + 1] == "4" and command[command.index("--home") + 1] == str(home)
    assert command[command.index("--threads") + 1] == "1"
    assert command[command.index("--log") + 1] == str(tmp_path / "logs" / "audio_20261108-1200.log")
    jobs_file = Path(command[command.index("--jobs") + 1])
    assert jobs_file.parent == tmp_path / "logs"                                # outside OneDrive, by the log
    assert [json.loads(line) for line in jobs_file.read_text(encoding="utf-8").splitlines()] == jobs
    if os.name == "nt":
        assert seen["creationflags"] & subprocess.CREATE_NO_WINDOW
        assert seen["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    assert seen["env"]["VOICEAI_TTS_HOME"] == str(home)
    assert "  a warning from onnxruntime" in lines and "  failed: audio-x-b: ValueError: no" in lines
    assert any(line.startswith("  2/2 made, 0.2 min of audio") for line in lines)


class FakeTTS:
    """Stands in for tts.py: synthesise writes bytes from the text and returns what tts.SynthResult has."""

    def __init__(self, fail: str = ""):
        self.calls: list[dict] = []
        self.fail = fail

    def synthesise(self, text, voice, out_path_mp3, speed=1.0, lexicon=None, **options):
        self.calls.append({"text": text, "voice": voice, "out": Path(out_path_mp3), "speed": speed, "lexicon": lexicon,
                           **options})
        if self.fail and self.fail in text:
            raise RuntimeError("the model fell over")
        data = b"ID3" + text.encode()
        Path(out_path_mp3).write_bytes(data)
        return SimpleNamespace(audio_seconds=0.4 * len(text.split()), synth_seconds=0.2 * len(text.split()),
                               mp3_bytes=len(data))


def job(folder: Path, sha: str, say: str) -> dict:
    return {"sha": sha, "name": f"audio-x-{sha[:4]}", "say": say, "voice": "bf_emma", "speed": 1.0, "kbps": 48,
            "lexicon": {"Naas": "/nˈAs/"}, "engine": build_audio.ENGINE, "mp3": str(folder / f"{sha}.mp3"),
            "meta": str(folder / f"{sha}.json")}


def test_the_batch_writes_each_clip_and_its_sidecar_and_carries_on_after_a_stop(tmp_path):
    cache = tmp_path / "cache"
    jobs = [job(cache, "a" * 64, "Banneri Naas. Before you go in: all clear."), job(cache, "b" * 64, "A broken one."),
            job(cache, "c" * 64, "Bannerj Cobh.")]
    engine, events = FakeTTS(fail="broken"), []
    log = tts_batch.Log(tmp_path / "logs" / "audio_20261108-1200.log")
    assert tts_batch.run(jobs, 1, tmp_path, log=log, report=events.append, tts=engine) == 1
    assert [event["event"] for event in events] == ["start", "clip", "clip", "clip", "end"]
    assert (events[0]["todo"], events[-1]["made"], events[-1]["failed"]) == (3, 2, 1)
    assert events[-1]["audio_seconds"] == pytest.approx(0.4 * (8 + 2))
    for call in engine.calls:   # the job's own lexicon only, the engine's normaliser on (its default)
        assert call["use_default_lexicon"] is False and "normalise_text" not in call
        assert call["lexicon"] == {"Naas": "/nˈAs/"} and call["kbps"] == 48 and call["speed"] == 1.0
        assert call["out"].name.endswith(".part.mp3")                         # a temporary name, then renamed
    assert sorted(path.name for path in cache.iterdir()) == sorted(f"{s * 64}.{x}" for s in "ac" for x in ("mp3", "json"))
    meta = json.loads((cache / f"{'a' * 64}.json").read_text(encoding="utf-8"))
    assert (meta["seconds"], meta["words"], meta["voice"], meta["engine"]) == (3.2, 8, "bf_emma", build_audio.ENGINE)
    assert meta["lexicon"] == {"Naas": "/nˈAs/"} and meta["say"] == jobs[0]["say"]
    text = (tmp_path / "logs" / "audio_20261108-1200.log").read_text(encoding="utf-8")
    assert "start: 3 jobs, 3 to make" in text and "FAILED" in text and "the model fell over" in text
    assert "end: 2 made, 1 failed" in text
    # Run again: what was made is skipped.
    again, events = FakeTTS(), []
    assert tts_batch.run(jobs, 1, tmp_path, log=log, report=events.append, tts=again) == 0
    assert [call["text"] for call in again.calls] == ["A broken one."] and events[0]["todo"] == 1


FAKE_ENGINE_MODULE = '''
from pathlib import Path
from types import SimpleNamespace

loaded = []


def get_engine(model="fp32", threads=None, allow_spinning=True):
    loaded.append((model, threads, allow_spinning))


def synthesise(text, voice, out_path_mp3, speed=1.0, lexicon=None, *, use_default_lexicon=True, **options):
    data = b"ID3" + text.encode()
    Path(out_path_mp3).write_bytes(data)
    return SimpleNamespace(audio_seconds=1.5, synth_seconds=0.5, mp3_bytes=len(data))
'''


def test_the_batch_command_line(tmp_path, capsys, monkeypatch):
    home = tmp_path / "engine"
    home.mkdir()
    (home / "tts.py").write_text(FAKE_ENGINE_MODULE, encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))                       # the batch adds the engine's folder
    sys.modules.pop("tts", None)
    try:
        jobs_file = tmp_path / "jobs.jsonl"
        jobs_file.write_text(json.dumps(job(tmp_path / "cache", "d" * 64, "Bannerj Naas.")) + "\n", encoding="utf-8")
        assert tts_batch.main(["--jobs", str(jobs_file), "--workers", "1", "--log", str(tmp_path / "run.log"),
                               "--home", str(home)]) == 0
        assert sys.modules["tts"].loaded[0][0] == "fp32"                     # the engine loaded once, up front
    finally:
        sys.modules.pop("tts", None)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["start", "clip", "end"] and events[1]["seconds"] == 1.5
    assert (tmp_path / "cache" / f"{'d' * 64}.mp3").read_bytes() == b"ID3Bannerj Naas."
    assert "made dddddddddddddddd audio-x-dddd: 1.5 s of audio" in (tmp_path / "run.log").read_text(encoding="utf-8")
