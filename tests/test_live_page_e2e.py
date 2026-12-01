"""Browser tests of the voice page with Playwright, with the server replaced by a scripted WebSocket.

The page's real JavaScript runs in a real browser. A tiny static server serves live/static; `/api/config` is answered
directly, and the `/ws` WebSocket is mocked with Playwright's `route_web_socket`, so each test pushes exactly the messages
the real server would send (ready, speech_start, partial, speech_end, heard, answer...) and checks what the page does. No
microphone, models or data are needed.

    py -m pip install pytest playwright && py -m playwright install chromium
    SCREENSHOTS=docs/img py -m pytest tests/test_live_page_e2e.py
"""
import base64
import json
import os
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

STATIC = Path(__file__).resolve().parents[1] / "live" / "static"
SHOTS = Path(os.environ["SCREENSHOTS"]) if os.environ.get("SCREENSHOTS") else None
CONFIG = {"personas": [{"login": "cara", "name": "Cara Quill", "team": "Convenience"},
                       {"login": "blake", "name": "Blake Carter", "team": "Multiples"}],
          "default": "cara", "voices": ["bf_emma", "bm_george"], "defaultVoice": "bf_emma", "voiceLabels": {}}


LOGO = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAABkElEQVR4nO2bMVbEMAxEx/O2oqbemiNwEg7JSTjC1tTUtNCHhNjxSLKj/DLrJ81I9m6evQYuLi4yUzyTvXw8/9SOfbx+uWgroxiOKkgZ3bh1Icosxq0KUWYzri4EZzavyM/I5Cp6dBTvhKMtCZ7J/BF9tAweRYtOIjk8W/db9VIZbDRqdFMRZGT29N8QxOfb959n9/cndx3Fu/trxj0KsfV+QDhSY75lnAJ6db/VlLoIW34IB46a8ZgJtO5+rwllEdZ8EcmhZXBV9yyXApEcnu3Nb4+lP1olUk9bq2VAJIdIDpEcIjlEcojkEMkhkkOrwOpdHavtMkb9MyOKpT8iObQMrpq2lrvFRHK49lD5PdDbPWX313wRDhw14XFQwq0P1L8GrWbU5oc4GLlXmvI8Iit7A6y2yDzPBv+bzTcEEXEQemgJPCZ/M9zTT0WQUanRTWWwkajVSySHLYNnmQUtOmkZPIJWfaUn2UjHaEcbw4ikanp0MDK5gt78RScl8Y2RJWnvDC1Je2tspnuDFxfIzS/LybI8gOwoRAAAAABJRU5ErkJggg==")   # a generated placeholder logo, so the page screenshots look right


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/config":
            body, kind = json.dumps(CONFIG).encode(), "application/json"
        elif path in ("/logo.png", "/favicon.ico"):
            body, kind = LOGO, "image/png"
        elif path in ("/", "/index.html"):
            body, kind = (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8"
        elif path.startswith("/static/") and (STATIC / path[len("/static/"):]).is_file():
            f = STATIC / path[len("/static/"):]
            body, kind = f.read_bytes(), {".css": "text/css", ".js": "text/javascript"}.get(f.suffix, "application/octet-stream")
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def base_url():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        launched = None
        for options in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
            try:
                launched = p.chromium.launch(**options)
                break
            except Exception:       # noqa: BLE001 - try the next browser
                continue
        if launched is None:
            pytest.skip("no browser available for Playwright")
        yield launched
        launched.close()


class Server:
    """The scripted stand-in for the real WebSocket server."""

    def __init__(self):
        self.received = []
        self.ws = None

    def handler(self, ws):
        self.ws = ws

        def on_message(raw):
            message = json.loads(raw)
            self.received.append(message)
            if message["type"] == "hello":
                ws.send(json.dumps({"type": "ready", "persona": message["persona"], "login": message["persona"],
                                    "today": "2026-11-09"}))

        ws.on_message(on_message)

    def push(self, **message):
        self.ws.send(json.dumps(message))


@pytest.fixture
def live(browser, base_url):
    context = browser.new_context(viewport={"width": 1280, "height": 760})
    page = context.new_page()
    server = Server()
    page.route_web_socket("**/ws", server.handler)
    page.goto(base_url + "/?persona=cara&today=2026-11-09")
    page.wait_for_selector('#app[data-state="idle"]')
    yield page, server
    context.close()


def shot(page, name):
    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(SHOTS / name))


def test_the_page_connects_says_hello_and_shows_the_idle_state(live):
    page, server = live
    assert server.received[0]["type"] == "hello" and server.received[0]["persona"] == "cara"
    assert page.locator("#state-pill").inner_text() == "Tap the mic to talk"
    assert page.get_by_label("Signed in as").locator("option").all_inner_texts() == ["Cara Quill · Convenience", "Blake Carter · Multiples"]
    assert page.get_by_role("button", name="Talk").is_visible()
    shot(page, "live-01-idle.png")


def test_speech_moves_the_page_through_hearing_and_thinking_to_the_answer(live):
    page, server = live
    server.push(type="speech_start")
    page.wait_for_selector('#app[data-state="hearing"]')
    server.push(type="partial", text="I'm at Bannerj Holy")
    assert "Holy" in page.locator("#you").inner_text()
    server.push(type="speech_end")
    page.wait_for_selector('#app[data-state="thinking"]')
    shot(page, "live-02-thinking.png")
    server.push(type="heard", text="I'm at Bannerj Holywell, what do I need to know?")
    server.push(type="answer", kind="text", turn=1, heard="I'm at Bannerj Holywell, what do I need to know?", sentences=[],
                chips=[{"label": "What's missing?", "ask": "what's missing"}, {"label": "My next call", "ask": "next call"}])
    page.wait_for_selector('#app[data-state="idle"]')
    assert "Holywell" in page.locator("#you").inner_text()
    assert page.locator("#chips .chip").all_inner_texts() == ["What's missing?", "My next call"]
    shot(page, "live-03-answer-with-chips.png")


def test_a_chip_sends_its_question_to_the_server(live):
    page, server = live
    server.push(type="answer", kind="text", turn=1, heard="hello", sentences=[], chips=[{"label": "My next call", "ask": "next call"}])
    page.locator("#chips .chip").click()
    page.wait_for_function("() => document.getElementById('app').dataset.state === 'thinking'")
    assert server.received[-1] == {"type": "text", "text": "next call", "source": "chip"}


def test_a_typed_question_is_sent_and_shown(live):
    page, server = live
    page.get_by_label("Type a question").fill("what is my next call")
    page.get_by_role("button", name="Ask", exact=True).click()
    page.wait_for_function("() => document.getElementById('app').dataset.state === 'thinking'")
    assert server.received[-1]["type"] == "text" and server.received[-1]["text"] == "what is my next call"
    assert "what is my next call" in page.locator("#you").inner_text()


def test_a_cough_is_dropped_and_unclear_speech_asks_again(live):
    page, server = live
    server.push(type="speech_start")
    page.wait_for_selector('#app[data-state="hearing"]')
    server.push(type="speech_dropped", busy=False)
    page.wait_for_function("() => document.getElementById('app').dataset.state !== 'hearing'")
    server.push(type="speech_end")
    page.wait_for_selector('#app[data-state="thinking"]')
    server.push(type="ignored", reason="unclear", busy=False)
    page.wait_for_selector('#app[data-state="idle"]')
    assert "Didn’t catch that" in page.locator("#you").inner_text()


def test_losing_the_server_shows_reconnecting_and_it_comes_back(live):
    page, server = live
    server.ws.close()
    page.wait_for_selector('#app[data-state="offline"]')
    assert page.locator("#state-pill").inner_text() == "Reconnecting…"
    page.wait_for_selector('#app[data-state="idle"]', timeout=8000)      # the page retries after 1.5 s
    assert page.locator("#state-pill").inner_text() == "Tap the mic to talk"


def test_switching_the_signed_in_rep_says_hello_again(live):
    page, server = live
    page.get_by_label("Signed in as").select_option("blake")
    page.wait_for_function("() => document.getElementById('app').dataset.state === 'idle'")
    assert [m for m in server.received if m["type"] == "hello"][-1]["persona"] == "blake"
