"""Drives the real console page in headless Chrome (fake microphone) against the real server with a scripted
stand-in model. Checks push-to-talk, playback, barge-in, the latency HUD, the cards and the live board.

Skipped automatically when Playwright or Chrome is not installed. Run:  python -m pytest tests/test_client_headless.py -s
"""
import asyncio
import os
import shutil
import threading
import time

import pytest

pw = pytest.importorskip("playwright.sync_api")
CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
pytestmark = pytest.mark.skipif(not CHROME, reason="no Chrome available")

import uvicorn  # noqa: E402
from google.genai import types  # noqa: E402

from server import config  # noqa: E402
from server.agent import build_agent  # noqa: E402
from server.main import create_app  # noqa: E402
from server.store import Store  # noqa: E402
from tests.test_bridge import FakeLlm, _call, _done, _heard, _say  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402

PORT = 8765


def _tone(seconds):
    import math
    import struct
    n = int(24000 * seconds)
    return struct.pack(f"<{n}h", *(int(6000 * math.sin(2 * math.pi * 440 * i / 24000)) for i in range(n)))


def _audio(seconds):
    data = _tone(seconds)
    step = 4800  # 100 ms chunks, as the Live API streams them
    return [LlmResponse(content=types.Content(role="model", parts=[types.Part(inline_data=types.Blob(data=data[i:i + step * 2], mime_type="audio/pcm;rate=24000"))]))
            for i in range(0, len(data), step * 2)]


async def script(conn, kind, payload):
    st = conn.state
    if kind == "activity_end":
        st["turn"] = st.get("turn", 0) + 1
        if st["turn"] == 1:      # first spoken turn: a grounded dose answer, long enough to interrupt
            await conn.emit(_heard("triphasic CT abdomen, 62 kg. Contrast evlo?"), _call("calc_contrast", protocol_id="P-ABD-3P", weight_kg=62))
        elif st["turn"] == 2:    # second spoken turn cuts in with a creatinine value
            await conn.emit(LlmResponse(interrupted=True), _heard("Oru nimisham, creatinine 1.8 irukku."), _call("calc_egfr", creatinine_mg_dl=1.8))
    elif kind == "tool_result" and payload.name == "calc_contrast":
        await conn.emit(*_audio(4.0), _say(f"62 kg-ku {payload.response['volume_ml']} mL."), _done())
    elif kind == "tool_result" and payload.name == "calc_egfr":
        await conn.emit(_call("prepare_action", action_type="contrast_approval", details="Triphasic for liver SOL"))
    elif kind == "tool_result" and payload.name == "prepare_action":
        st["draft"] = payload.response.get("draft_id")
        await conn.emit(*_audio(0.6), _say("eGFR 43. Approval request anuppattuma?"), _done())
    elif kind == "text" and "tapped Confirm" in payload:
        await conn.emit(_call("commit_action", draft_id=st["draft"]))
    elif kind == "tool_result" and payload.name == "commit_action":
        await conn.emit(*_audio(0.4), _say(f"Anuppitten. Ticket {payload.response.get('ticket_id')}."), _done())
    elif kind == "text" and "SYSTEM EVENT" in payload:
        await conn.emit(*_audio(0.4), _say("Radiologist request-a paathutu irukkaanga."), _done())


@pytest.fixture(scope="module")
def server():
    config.ACK_DELAY_S = 1.0
    llm = FakeLlm()
    object.__setattr__(llm, "script", script)
    object.__setattr__(llm, "conns", [])
    object.__setattr__(llm, "requests", [])
    store = Store(":memory:")
    srv = uvicorn.Server(uvicorn.Config(create_app(agent=build_agent(model=llm), store=store), host="127.0.0.1", port=PORT, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(50):
        if srv.started:
            break
        time.sleep(0.1)
    yield store, llm
    srv.should_exit = True
    th.join(timeout=5)


def test_console_in_headless_chrome(server, tmp_path):
    store, llm = server
    shot = os.environ.get("SCANSAATHI_SHOT", str(tmp_path / "console.png"))
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required", "--no-sandbox"])
        page = browser.new_page(viewport={"width": 1360, "height": 800})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        page.goto(f"http://127.0.0.1:{PORT}/")
        page.wait_for_function("document.getElementById('noiseSrc').textContent.includes('loads on Connect')", timeout=5000)
        page.select_option("#snr", "10")                       # chosen before connecting: must apply once audio starts
        page.check("#monitor")
        page.click("#ptt")                                     # connect: mic permission, worklets, websocket
        page.wait_for_function("document.getElementById('status').textContent.includes('push-to-talk')", timeout=15000)
        assert page.inner_text("#ptt") == "Hold to talk"
        has_recording = (config.CLIENT_DIR / "noise" / "mri.wav").exists()         # decoded by Chrome when present
        assert ("recording (mri.wav)" if has_recording else "synthetic") in page.inner_text("#noiseSrc")
        page.wait_for_timeout(400)
        assert page.evaluate("window.__scansaathi.noiseGain.gain.value") > 0.01          # noise is in the model's input
        assert page.evaluate("window.__scansaathi.monitorGain.gain.value") > 0.3        # and audible in the headset
        page.select_option("#snr", "5")

        # Turn 1: hold space, speak (fake mic), release. Expect a grounded answer and a first-audio reading.
        page.keyboard.down("Space"); page.wait_for_timeout(700); page.keyboard.up("Space")
        page.wait_for_function("document.getElementById('hudTtfa').textContent.includes(' s')", timeout=10000)
        page.wait_for_function("document.getElementById('source').textContent.includes('93 mL')", timeout=5000)
        assert "CT Protocol Book v7" in page.inner_text("#source")
        assert page.evaluate("window.__scansaathi.playing") is True

        # Turn 2: cut in while the agent is still speaking. Playback must go silent at once.
        page.wait_for_timeout(600)
        page.keyboard.down("Space")
        page.wait_for_function("document.getElementById('hudBarge').textContent.includes('ms')", timeout=3000)
        barge_ms = int(page.inner_text("#hudBarge").split()[1])
        assert page.evaluate("window.__scansaathi.playing") is False
        page.wait_for_timeout(500); page.keyboard.up("Space")
        page.wait_for_function("document.getElementById('draft').textContent.includes('eGFR')", timeout=8000)
        assert "interrupted" in page.inner_text("#log")
        assert "43" in page.inner_text("#draft") and "4471" in page.inner_text("#draft")
        assert store.board()["tickets"] == []                  # drafted, nothing written

        # Confirm by tap, then watch the ticket land and get acknowledged by the mock desk.
        page.click("#btnConfirm")
        page.wait_for_function("document.getElementById('tickets').textContent.includes('RAD-2291')", timeout=8000)
        page.wait_for_function("document.getElementById('tickets').textContent.includes('Acknowledged')", timeout=8000)
        assert "committed" in page.inner_text("#draftState").lower()
        assert "₹" in page.inner_text("#hudCost") and page.inner_text("#hudCost") != "₹0.00"
        page.wait_for_timeout(800)
        page.screenshot(path=shot)
        ttfa = page.inner_text("#hudTtfa")
        browser.close()
    assert not errors, errors
    assert barge_ms < 300, barge_ms
    conn = llm.conns[0]
    kinds = [type(b).__name__ for b in conn.realtime]
    assert conn.spoken_turns == 2 and kinds.count("ActivityStart") == kinds.count("ActivityEnd") and kinds.count("Blob") > 20
    assert all(len(b.data) == 1280 for b in conn.realtime if isinstance(b, types.Blob))     # 40 ms of 16 kHz PCM16
    metrics = [r["data"] for r in store.audit_rows() if r["event"] == "client_metrics"]
    assert any("ttfa_ms" in m for m in metrics) and any("barge_in_ms" in m for m in metrics)
    print(f"\nheadless console: {ttfa}; barge-in {barge_ms} ms; mic frames {kinds.count('Blob')}; screenshot {shot}")
