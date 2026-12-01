"""VoiceAIFile's spoken replies (step 3, 8 Nov 2026), run offline: the flow's own definition is walked with its
expressions evaluated (test_deploy_agent's Wdl, with the few functions this flow uses), for a rep, an owner and a caller
with no email, against files in data/app and data/audio. A name starting audio- is a clip in data/audio, returned as its
base64 content as is; a rep has only the clips under their own <who>, owners and managers any; a clip that isn't there
is "missing" and one the caller may not have is "refused", unread. Every other name is answered exactly by the rules
the flow had before (the plain-name check, then the caller's own open file or an owner). Then lock-test and data-check
run against the same flow offline: their audio cases expect what the flow does."""
import base64
import json

import pytest

import build_app_data
import deploy_app
from test_deploy_agent import NOW, Wdl

CFG = {"excel": {"file_path": "/Documents/Client/VoiceAI/agent_kit/VoiceAI_Agent_Data.xlsx"},
       "app": {"file_flow_id": "flow-file"}}
OWNER, MANAGER = "owner@example.com", "manager@example.com"
REPA, REPD = "user@example.com", "user@example.com"
APP_DIR, AUDIO_DIR = deploy_app.app_folder_path(CFG), deploy_app.audio_folder_path(CFG)
MP3 = b"\xff\xfb\x90\x64" + bytes(range(256)) * 8   # an MP3's bytes, as far as the flow is concerned


class FlowWdl(Wdl):
    """Wdl with what VoiceAIFile uses besides: the trigger's headers, length, startsWith (not case-sensitive, as the
    flow engine's is), base64ToString and an action's body."""

    def __init__(self, caller, name, ran):
        super().__init__(NOW, {"name": name}, ran)
        self.headers = {} if caller is None else {"x-ms-user-email": caller}

    def _call(self, name, a):
        extra = {"triggerOutputs": lambda: {"headers": self.headers}, "length": lambda: len(a[0]),
                 "startsWith": lambda: a[0].lower().startswith(a[1].lower()),
                 "base64ToString": lambda: base64.b64decode(a[0]).decode("utf-8"),
                 "body": lambda: (self.ran.get(a[0]) or {}).get("body")}
        return extra[name]() if name in extra else super()._call(name, a)


def _holds(condition, wdl) -> bool:
    (operator, operands), = condition.items()
    if operator == "and":
        return all(_holds(c, wdl) for c in operands)
    if operator == "or":
        return any(_holds(c, wdl) for c in operands)
    if operator == "not":
        return not _holds(operands, wdl)
    left, right = (wdl.value(x) for x in operands)
    return {"equals": lambda: str(left).lower() == str(right).lower() if isinstance(left, str) else left == right,
            "contains": lambda: right in left, "startsWith": lambda: left.lower().startswith(right.lower()),
            "greater": lambda: left > right, "lessOrEquals": lambda: left <= right}[operator]()


def run_flow(definition, caller, name, files):
    """What VoiceAIFile answers caller (an email, or None for no header) for name, with files ({OneDrive path:
    bytes}): (status, data, caller, the paths it read). Actions run in runAfter order; a Response whose runAfter isn't
    met is skipped; exactly one Response answers."""
    ran, read, answers = {}, [], []
    wdl = FlowWdl(caller, name, ran)

    def run(actions):
        pending = dict(actions)
        while pending:
            ready = [k for k, a in pending.items() if all(dep in ran for dep in a.get("runAfter", {}))]
            assert ready, f"runAfter cycle: {list(pending)}"
            for key in ready:
                action = pending.pop(key)
                if not all(ran[dep]["status"] in states for dep, states in action.get("runAfter", {}).items()):
                    ran[key] = {"status": "Skipped"}
                elif action["type"] == "If":
                    branch = action["actions"] if _holds(action["expression"], wdl) else action["else"]["actions"]
                    run(branch)
                    ran[key] = {"status": "Succeeded"}
                elif action["type"] == "OpenApiConnection":
                    assert action["inputs"]["host"]["operationId"] == "GetFileContentByPath"
                    path = wdl.value(action["inputs"]["parameters"]["path"])
                    read.append(path)
                    found = files.get(path)
                    ran[key] = ({"status": "Succeeded", "body": {"$content-type": "application/octet-stream",
                                                                 "$content": base64.b64encode(found).decode("ascii")}}
                                if found is not None else {"status": "Failed"})
                elif action["type"] == "Response":
                    answers.append({field: wdl.value(value) for field, value in action["inputs"]["body"].items()})
                    ran[key] = {"status": "Succeeded"}

    run(definition["actions"])
    assert len(answers) == 1, answers
    return answers[0]["status"], answers[0]["data"], answers[0]["caller"], read


def who(login):
    return build_app_data.who_of(login)


FILES = {
    f"{APP_DIR}open-cara-quill-example-com.json": '{"me": "Cara"}'.encode("utf-8"),
    f"{APP_DIR}open-blake-carter-example-com.json": b'{"me": "Blake"}',
    f"{APP_DIR}tests.json": b'{"golden": []}',
    f"{APP_DIR}tiles-cara-quill.json": b'{"tiles": []}',
    f"{AUDIO_DIR}audio-{who(REPA)}-sto2071-brief.mp3": MP3,
    f"{AUDIO_DIR}audio-{who(REPA)}-rep-scorecard.mp3": MP3[::-1],
    f"{AUDIO_DIR}audio-{who(REPD)}-sto955-gaps.mp3": MP3 + b"tommy",
}


@pytest.fixture(scope="module")
def flow():
    return deploy_app.file_flow_definition(CFG, owners=[OWNER, MANAGER])


def test_a_rep_hears_their_own_clips_as_base64_and_nothing_else(flow):
    mine = f"audio-{who(REPA)}-sto2071-brief"
    state, data, caller, read = run_flow(flow, REPA, mine, FILES)
    assert (state, caller, read) == ("ok", REPA, [f"{AUDIO_DIR}{mine}.mp3"])
    assert data == base64.b64encode(MP3).decode("ascii")          # the file's base64 as is, no base64ToString
    assert base64.b64decode(data) == MP3
    # Their own clip that isn't built: let through, read, missing.
    assert run_flow(flow, REPA, f"audio-{who(REPA)}-route-20261109", FILES)[:2] == ("missing", "")
    # Another rep's clip, real or not: refused, and nothing is read.
    for theirs in (f"audio-{who(REPD)}-sto955-gaps", f"audio-{who(REPD)}-rep-scorecard"):
        state, data, _, read = run_flow(flow, REPA, theirs, FILES)
        assert (state, data, read) == ("refused", "", []), theirs
    # Their own <who> must be followed by "-": the bare prefix, or a longer login that starts the same, isn't theirs.
    assert run_flow(flow, REPA, f"audio-{who(REPA)}", FILES)[0] == "refused"
    assert run_flow(flow, "cara.quill@example.co", f"audio-{who(REPA)}-sto2071-brief", FILES)[0] == "refused"


def test_owners_and_managers_hear_any_reps_clips(flow):
    for login in (OWNER, MANAGER):
        for path, content in FILES.items():
            if path.startswith(AUDIO_DIR):
                name = path[len(AUDIO_DIR):-len(".mp3")]
                state, data, caller, _ = run_flow(flow, login, name, FILES)
                assert (state, base64.b64decode(data), caller) == ("ok", content, login), (login, name)
        assert run_flow(flow, login, "audio-no-such-clip", FILES)[:2] == ("missing", "")


def test_no_caller_hears_nothing(flow):
    for name in (f"audio-{who(REPA)}-sto2071-brief", "audio--x", "open-cara-quill-example-com"):
        state, data, caller, read = run_flow(flow, None, name, FILES)
        assert (state, data, caller, read) == ("refused", "", "", []), name
    # With no email the caller's <who> is blank: "audio--" (an empty <who>) is no one's.
    assert run_flow(flow, "", "audio---x", FILES)[0] == "refused"


def test_clip_names_get_the_plain_name_check_and_a_longer_limit(flow):
    base = f"audio-{who(REPA)}-"
    for bad in (base + "../x", base + "sto2071.brief", base + "a/b", base + "a\\b", base + "a:b", base + "a%20b",
                base + "x" * (build_app_data.MAX_CLIP_NAME - len(base) + 1)):
        state, data, _, read = run_flow(flow, OWNER, bad, FILES)
        assert (state, data, read) == ("bad-name", "", []), bad
    longest = base + "x" * (build_app_data.MAX_CLIP_NAME - len(base))
    assert len(longest) == build_app_data.MAX_CLIP_NAME > build_app_data.MAX_NAME
    assert run_flow(flow, REPA, longest, FILES)[0] == "missing"   # long, but a clip: checked, read, not there


def _old_rules(caller, name, owners):
    """What VoiceAIFile answered before step 3 (deploy_app.file_flow_definition's docstring then): a plain name of 1
    to 64 characters, else bad-name; then an owner's or manager's any file, or the caller's own open file, else
    refused unread; then ok if data/app has it, else missing."""
    if not 0 < len(name) <= build_app_data.MAX_NAME or any(c in name for c in build_app_data.NOT_IN_A_NAME):
        return "bad-name"
    caller = (caller or "").lower()
    if not caller or not (caller in owners or name.lower() == build_app_data.open_file(caller)):
        return "refused"
    return "ok" if f"{APP_DIR}{name}.json" in FILES else "missing"


def test_every_other_name_is_answered_as_before(flow):
    names = ["open-cara-quill-example-com", "open-blake-carter-example-com", "tests", "tiles-cara-quill",
             "no-such-file", "../app", "open-cara-quill-example-com.json", "x" * 64, "x" * 65, "y" * 80,
             "audi-o", "audio", "a:b", "a%b", "a\\b", ""]
    for caller in (REPA, REPD, OWNER, MANAGER, "user@example.com", None):
        for name in names:
            state, data, _, read = run_flow(flow, caller, name, FILES)
            assert state == _old_rules(caller, name, {OWNER, MANAGER}), (caller, name)
            assert all(path.startswith(APP_DIR) for path in read), (caller, name)
            if state == "ok":
                assert data == FILES[f"{APP_DIR}{name}.json"].decode("utf-8")   # the JSON as text, as before


def test_the_trigger_is_unchanged_so_the_app_needs_no_re_binding(flow):
    trigger = flow["triggers"]["manual"]
    assert trigger["kind"] == "PowerAppV2" and trigger["inputs"]["schema"]["required"] == ["name"]
    assert trigger["inputs"]["schema"]["properties"] == {"name": {
        "title": "name", "type": "string", "x-ms-content-hint": "TEXT", "x-ms-dynamically-added": True,
        "description": "A file in data/app without .json: open-<login>, tiles-<rep> or tests."}}
    clip = flow["actions"]["Is_it_a_plain_file_name"]["actions"]["Is_it_a_spoken_reply"]
    get = clip["actions"]["May_the_caller_hear_it"]["actions"]["Get_the_clip"]["inputs"]
    assert (get["host"]["operationId"], get["parameters"]["inferContentType"]) == ("GetFileContentByPath", False)
    assert get["parameters"]["path"] == "/Documents/Client/VoiceAI/data/audio/@{triggerBody()?['name']}.mp3"
    body = clip["actions"]["May_the_caller_hear_it"]["actions"]["Respond_with_the_clip"]["inputs"]["body"]
    assert body["data"] == "@{body('Get_the_clip')?['$content']}" and "base64ToString" not in json.dumps(body)
    assert deploy_app.OWN_CLIPS == f"concat('audio-', {deploy_app.WHO}, '-')"
    assert deploy_app.OWN_FILE == f"concat('open-', {deploy_app.WHO})"


def test_every_clip_this_weeks_build_could_have_is_a_name_the_flow_serves(flow):
    """Every store reply under every rep who can open the store, every rep answer and a calls clip for every day:
    audio-<who>-<what> as the contract spells it, a plain name within the clip limit, and the rep gets it."""
    brief = json.loads(build_app_data.BRIEF.read_text(encoding="utf-8"))
    logins = {rep["sm"]: rep["login"] for rep in brief["sms"]}
    days = sorted({call["date"].replace("-", "") for call in brief["route"]})
    longest = ""
    for store in brief["stores"]:
        for rep in {store["sm"], store.get("kpi_rep") or store["sm"]}:
            for word, _ in build_app_data.AUDIO_SECTIONS.values():
                name = build_app_data.clip_name(logins[rep], f"{store['key'].lower()}-{word}")
                assert build_app_data.servable_clip(name), name
                longest = max(longest, name, key=len)
    for rep, login in logins.items():
        for what in [f"rep-{answer}" for answer in build_app_data.lookup.REP_SECTIONS] + [f"route-{d}" for d in days]:
            name = build_app_data.clip_name(login, what)
            assert build_app_data.servable_clip(name), name
            longest = max(longest, name, key=len)
    assert len(longest) <= build_app_data.MAX_CLIP_NAME   # 52 on 8 Nov 2026
    login = next(l for rep, l in logins.items() if longest.startswith(build_app_data.clip_name(l, "")))
    assert run_flow(flow, login, longest, FILES)[0] == "missing"   # theirs, served (not built in this test)


# ---- lock-test and data-check, offline, against the same flow ---------------------------------------------------------
def _offline(monkeypatch, tmp_path, clips: dict[str, bytes], me=OWNER):
    """deploy_app's live calls answered by the flow above: deploy_file_flow keeps the owners deployed, _ask runs the
    flow as me with what's in tmp_path's data/app and data/audio."""
    app_dir, audio_dir = tmp_path / "app", tmp_path / "audio"
    app_dir.mkdir()
    audio_dir.mkdir()
    for path, content in FILES.items():
        if path.startswith(APP_DIR):
            (app_dir / path[len(APP_DIR):]).write_bytes(content)
    (app_dir / f"{build_app_data.open_file(me)}.json").write_bytes(b'{"me": "owner"}')
    for name, content in clips.items():
        (audio_dir / f"{name}.mp3").write_bytes(content)
    files = {f"{APP_DIR}{p.name}": p.read_bytes() for p in app_dir.iterdir()}
    files |= {f"{AUDIO_DIR}{p.name}": p.read_bytes() for p in audio_dir.iterdir()}
    deployed = {"owners": None}
    monkeypatch.setattr(deploy_app, "APP_FILES", app_dir)
    monkeypatch.setattr(deploy_app, "AUDIO_FILES", audio_dir)
    monkeypatch.setattr(deploy_app, "owner_logins", lambda: [me])
    monkeypatch.setattr(deploy_app, "manager_logins", lambda: [MANAGER])
    monkeypatch.setattr(deploy_app, "rep_logins", lambda: [REPD, REPA])
    monkeypatch.setattr(deploy_app.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(deploy_app, "deploy_file_flow", lambda cfg, owners=None: deployed.update(owners=owners))

    def ask(cfg, name):
        owners = [me, MANAGER] if deployed["owners"] is None else deployed["owners"]
        state, data, caller, _ = run_flow(deploy_app.file_flow_definition(CFG, owners=owners), me, name, files)
        return state, data, caller, 0.1
    monkeypatch.setattr(deploy_app, "_ask", ask)
    return deployed


@pytest.mark.parametrize("built", [False, True])
def test_lock_test_proves_a_rep_hears_only_their_own_clips(monkeypatch, tmp_path, capsys, built):
    clips = {f"audio-{who(REPD)}-sto955-gaps": MP3, f"audio-{who(REPA)}-rep-scorecard": MP3[:99]} if built else {}
    deployed = _offline(monkeypatch, tmp_path, clips)
    assert deploy_app.lock_test(CFG) == 0
    out = capsys.readouterr().out
    assert deployed["owners"] is None   # restored with the owners
    me = build_app_data.clip_name(OWNER, "rep-scorecard")
    assert f"{me} (their own spoken reply: let through, and owners have none of their own) -> missing" in out
    # Another rep's: the first clip built that isn't the caller's, else one made up (refused unread either way).
    theirs = sorted(clips)[0] if built else build_app_data.clip_name(REPD, "rep-scorecard")
    assert f"{theirs} (another rep's spoken reply) -> refused" in out
    assert "the lock holds: an ordinary caller gets only their own file and their own spoken replies" in out
    owner_line = next(line for line in out.splitlines() if line.startswith("as an owner"))
    assert (" -> ok " in owner_line and "identical to the file" in owner_line) if built else " -> missing " in owner_line


def test_lock_cases_expect_what_the_flow_does():
    cases = deploy_app.lock_cases(OWNER, [REPD, REPA], [f"audio-{who(OWNER)}-rep-scorecard", "audio-x-y"])
    assert [expected for _, expected, _ in cases] == ["ok", "refused", "refused", "refused", "ok", "refused"]
    assert cases[-1][0] == "audio-x-y"   # a real clip that isn't the caller's


def test_data_check_compares_a_few_clips_byte_for_byte(monkeypatch, tmp_path, capsys):
    clips = {f"audio-{who(REPA)}-sto{n}-brief": MP3 + bytes([n]) for n in range(1, 8)}
    _offline(monkeypatch, tmp_path, clips)
    assert deploy_app.data_check(CFG) == 0
    out = capsys.readouterr().out
    compared = [line for line in out.splitlines() if "once decoded" in line]
    assert len(compared) == deploy_app.AUDIO_SAMPLE and all("identical to" in line for line in compared)
    assert "'audio-no-such-clip': missing" in out
    # A clip that differs from the file the build made is a failure.
    (tmp_path / "audio" / f"audio-{who(REPA)}-sto1-brief.mp3").write_bytes(b"changed since")
    assert deploy_app.data_check(CFG) == 1
    assert "DIFFERENT from data/audio/" in capsys.readouterr().out


def test_data_check_with_no_clips_built_checks_the_files_only(monkeypatch, tmp_path, capsys):
    _offline(monkeypatch, tmp_path, {})
    assert deploy_app.data_check(CFG) == 0
    out = capsys.readouterr().out
    assert "no spoken replies in data/audio yet" in out and "once decoded" not in out


def test_spread_and_decoded():
    assert deploy_app.spread(list(range(10)), 3) == [0, 4, 9] and deploy_app.spread([1, 2], 3) == [1, 2]
    assert deploy_app.decoded(base64.b64encode(MP3).decode()) == MP3 and deploy_app.decoded("not base64!") is None
