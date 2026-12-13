"""End-to-end test of the WebSocket bridge through the real ADK live flow, with a scripted stand-in for the model.

No network and no credentials: this proves the plumbing (audio relay, tool loop, UI events, confirm gate, handoff
acknowledgement), not the model's behaviour.
"""
import asyncio
import concurrent.futures
import contextlib
import json

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from starlette.testclient import TestClient

from server import config
from server.agent import build_agent
from server.main import create_app
from server.store import Store

AUDIO = b"\x01\x00" * 2400  # 100 ms of 24 kHz PCM16


def _audio():
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(inline_data=types.Blob(data=AUDIO, mime_type="audio/pcm;rate=24000"))]))


def _say(text):
    return LlmResponse(output_transcription=types.Transcription(text=text, finished=True))


def _heard(text):
    return LlmResponse(input_transcription=types.Transcription(text=text, finished=True))


def _heard_part(text):
    return LlmResponse(input_transcription=types.Transcription(text=text, finished=False), partial=True)


def _call(name, **args):
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id=f"fc-{name}", name=name, args=args))]))


def _done():
    # ADK's Gemini live connection converts Live usage into this generate-content usage type.
    um = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=400, candidates_token_count=150, total_token_count=550,
        prompt_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=100),
                               types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=300)],
        candidates_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=150)])
    return LlmResponse(turn_complete=True, usage_metadata=um)


class FakeConn(BaseLlmConnection):
    def __init__(self, script):
        self.out: asyncio.Queue = asyncio.Queue()
        self.script, self.realtime, self.contents, self.state = script, [], [], {}
        self.spoken_turns, self._audio_in_activity = 0, False

    async def emit(self, *responses):
        for r in responses:
            await self.out.put(r)

    async def send_history(self, history):
        pass

    async def send_content(self, content):
        await self._send_content(content)

    async def _send_content(self, content, *, partial=False):
        self.contents.append(content)
        for p in content.parts or []:
            if p.function_response:
                await self.script(self, "tool_result", p.function_response)
            elif p.text:
                await self.script(self, "text", p.text)

    async def send_realtime(self, blob):
        self.realtime.append(blob)
        if isinstance(blob, types.ActivityStart):
            self._audio_in_activity = False
        elif isinstance(blob, types.Blob):
            self._audio_in_activity = True
            self.n_blobs = getattr(self, "n_blobs", 0) + 1
            if self.n_blobs % 25 == 0:                                         # lets a script react to streamed audio
                await self.script(self, "audio_chunk", self.n_blobs)
        elif isinstance(blob, types.ActivityEnd) and self._audio_in_activity:   # a spoken turn, not wrapped text
            self.spoken_turns += 1
            await self.script(self, "activity_end", None)

    async def receive(self):
        while True:
            r = await self.out.get()
            if r is None:
                return
            yield r

    async def close(self):
        await self.out.put(None)


class FakeLlm(BaseLlm):
    model: str = "fake-live"
    conns: list = []
    requests: list = []
    script: object = None

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ok")]))

    @contextlib.asynccontextmanager
    async def connect(self, llm_request):
        conn = FakeConn(self.script)
        self.conns.append(conn)
        self.requests.append(llm_request)
        try:
            yield conn
        finally:
            await conn.close()


def _client(script, monkeypatch, **cfg):
    for k, v in cfg.items():
        monkeypatch.setattr(config, k, v)
    llm = FakeLlm()
    object.__setattr__(llm, "script", script)
    object.__setattr__(llm, "conns", [])
    object.__setattr__(llm, "requests", [])
    store = Store(":memory:")
    return TestClient(create_app(agent=build_agent(model=llm), store=store)), llm, store


@contextlib.contextmanager
def _ws(client, url):
    """Open a console socket. On exit the test client cancels an endpoint that is still tearing down its live
    session and reports that as CancelledError; that is harness teardown, not a server failure, so it is ignored
    once the test body has finished cleanly."""
    finished = False
    try:
        with client.websocket_connect(url) as ws:
            yield ws
            finished = True
    except concurrent.futures.CancelledError:
        if not finished:
            raise


def _collect(ws, until, limit=80):
    """Read frames until a JSON message satisfies `until`. Returns (json messages, audio byte count)."""
    msgs, audio = [], 0
    for _ in range(limit):
        m = ws.receive()
        if m["type"] == "websocket.close":
            raise AssertionError(f"socket closed early; got {msgs}")
        if m.get("bytes") is not None:
            audio += len(m["bytes"])
            continue
        if m.get("text"):
            j = json.loads(m["text"])
            msgs.append(j)
            if until(j):
                return msgs, audio
    raise AssertionError(f"did not see the expected message; got {[m['type'] for m in msgs]}")


def test_grounded_answer_roundtrip(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text":
            await conn.emit(_call("calc_contrast", protocol_id="P-ABD-3P", weight_kg=62))
        elif kind == "tool_result":
            assert payload.name == "calc_contrast"
            await conn.emit(_audio(), _say(f"{payload.response['volume_ml']} mL"), _done())

    client, llm, store = _client(script, monkeypatch)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_text(json.dumps({"type": "text", "text": "triphasic, 62 kg, contrast evlo?"}))
        msgs, audio = _collect(ws, lambda j: j["type"] == "usage")
    kinds = [m["type"] for m in msgs]
    assert audio == len(AUDIO)
    assert "tool_call" in kinds and "turn_complete" in kinds
    assert any(m["type"] == "tool" and m["name"] == "calc_contrast" for m in msgs)
    cite = next(m for m in msgs if m["type"] == "citation")
    assert cite["doc"] == "CT Protocol Book v7" and "93 mL" in cite["quote"]
    assert any(m["type"] == "transcript" and m["role"] == "agent" and "93" in m["text"] for m in msgs)
    usage = msgs[-1]
    assert usage["audio_in"] == 100 and usage["text_in"] == 300 and usage["audio_out"] == 150
    assert usage["usd"] == pytest.approx((100 * 3 + 300 * 0.75 + 150 * 12) / 1e6, rel=1e-3)
    # The declarations the model receives: every tool present, and blocking so answers wait for results.
    decls = {d.name: d for t in llm.requests[0].config.tools for d in (t.function_declarations or [])}
    assert {"calc_contrast", "calc_egfr", "search_knowledge", "prepare_action", "commit_action", "escalate_oncall"} <= set(decls)
    assert decls["calc_contrast"].behavior == types.Behavior.BLOCKING
    assert "tool_context" not in json.dumps(decls["prepare_action"].model_dump(exclude_none=True), default=str)
    assert "ROOM CARD" in str(llm.requests[0].config.system_instruction)


def test_fault_ticket_handoff_with_push_to_talk_confirm(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text" and "SYSTEM EVENT" in payload:
            conn.state["announced"] = payload
            await conn.emit(_audio(), _say("Service desk acknowledged."), _done())
        elif kind == "text":
            await conn.emit(_call("lookup_error_code", code="3207"))
        elif kind == "tool_result" and payload.name == "lookup_error_code":
            await conn.emit(_call("prepare_action", action_type="fault_ticket", error_code=payload.response["code"],
                                  scanner_down="yes", patient_on_table="no", details="Returned after warm-up"))
        elif kind == "tool_result" and payload.name == "prepare_action":
            conn.state["draft"] = payload.response["draft_id"]
            await conn.emit(_audio(), _say(payload.response["read_back"]), _done())
        elif kind == "activity_end":
            await conn.emit(_heard("Aama, confirm."), _call("commit_action", draft_id=conn.state["draft"]))
        elif kind == "tool_result" and payload.name == "commit_action":
            conn.state["commit"] = payload.response
            await conn.emit(_audio(), _say(f"Ticket {payload.response.get('ticket_id')}"), _done())

    client, llm, store = _client(script, monkeypatch, ACK_DELAY_S=0.3)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "E-3207 warm-up-ku apram thirumba varudhu, patient table-la illa"}))
        msgs, _ = _collect(ws, lambda j: j["type"] == "turn_complete")
        draft = next(m for m in msgs if m["type"] == "draft")
        assert draft["queue"] == "Vendor service desk" and store.board()["tickets"] == []
        # push-to-talk turn: activity start, audio, activity end
        ws.send_text(json.dumps({"type": "activity_start"}))
        ws.send_bytes(b"\x00\x00" * 1600)
        ws.send_text(json.dumps({"type": "activity_end"}))
        msgs, _ = _collect(ws, lambda j: j["type"] == "ack")
    conn = llm.conns[0]
    kinds = [type(b).__name__ for b in conn.realtime]
    i = kinds.index("Blob")
    assert kinds[i - 1:i + 2] == ["ActivityStart", "Blob", "ActivityEnd"] and conn.realtime[i].mime_type == "audio/pcm;rate=16000"
    assert conn.spoken_turns == 1
    # typed text and system events go in as plain text turns: a marked turn without audio is rejected by the API
    assert kinds.count("ActivityStart") == kinds.count("ActivityEnd") == 1 and "SYSTEM EVENT" in conn.state["announced"]
    committed = next(m for m in msgs if m["type"] == "committed")
    assert committed["ticket_id"] == "RAD-2291" and conn.state["commit"]["status"] == "committed"
    ticket = store.board()["tickets"][0]
    assert ticket["status"] == "Acknowledged" and ticket["payload"]["error_code"] == "E-3207"
    assert any(m["type"] == "board" for m in msgs)
    events = [r["event"] for r in store.audit_rows()]
    assert {"session_start", "draft", "commit", "ack", "tool"} <= set(events)


def test_commit_without_spoken_confirm_is_refused(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text":
            await conn.emit(_call("prepare_action", action_type="stat_flag", details="Suspected stroke inside window"))
        elif kind == "tool_result" and payload.name == "prepare_action":
            # A model that skips the read-back and commits straight away.
            await conn.emit(_call("commit_action", draft_id=payload.response["draft_id"]))
        elif kind == "tool_result" and payload.name == "commit_action":
            conn.state["commit"] = payload.response
            await conn.emit(_audio(), _done())

    client, llm, store = _client(script, monkeypatch, CONFIRM_WAIT_S=0.2)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "mark this STAT"}))
        msgs, _ = _collect(ws, lambda j: j["type"] == "turn_complete")
    assert llm.conns[0].state["commit"]["status"] == "refused"
    assert any(m["type"] == "gate" and m["decision"] == "none" for m in msgs)
    assert store.board()["tickets"] == []


def _speak(ws):
    ws.send_text(json.dumps({"type": "activity_start"}))
    ws.send_bytes(b"\x00\x00" * 1600)
    ws.send_text(json.dumps({"type": "activity_end"}))


def test_confirm_transcribed_in_tamil_script_passes_the_gate(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text":
            await conn.emit(_call("prepare_action", action_type="stat_flag", details="Suspected stroke inside window"))
        elif kind == "tool_result" and payload.name == "prepare_action":
            conn.state["draft"] = payload.response["draft_id"]
            await conn.emit(_audio(), _say(payload.response["read_back"]), _done())
        elif kind == "activity_end":
            # fragments first, the commit before the whole-utterance transcript has landed
            await conn.emit(_heard_part("கன்"), _heard_part("பார்ம்"), _call("commit_action", draft_id=conn.state["draft"]),
                            _heard("கன்பார்ம்."))
        elif kind == "tool_result" and payload.name == "commit_action":
            conn.state["commit"] = payload.response
            await conn.emit(_audio(), _done())

    client, llm, store = _client(script, monkeypatch, ACK_DELAY_S=-1)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "mark this STAT"}))
        _collect(ws, lambda j: j["type"] == "turn_complete")
        _speak(ws)
        msgs, _ = _collect(ws, lambda j: j["type"] == "turn_complete")
    assert llm.conns[0].state["commit"]["status"] == "committed" and len(store.board()["tickets"]) == 1
    heard = [m for m in msgs if m["type"] == "transcript" and m["role"] == "user"]
    assert [m["final"] for m in heard] == [False, False, True] and not any(m["type"] == "gate" for m in msgs)


def test_transcript_of_the_request_landing_after_the_draft_does_not_confirm_it(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "activity_end":
            await conn.emit(_call("prepare_action", action_type="stat_flag", details="Suspected stroke inside window"))
        elif kind == "tool_result" and payload.name == "prepare_action":
            # "ok, aama, mark it" is transcribed only now, and the model commits without a read-back
            await conn.emit(_heard("Ok, aama."), _call("commit_action", draft_id=payload.response["draft_id"]))
        elif kind == "tool_result" and payload.name == "commit_action":
            conn.state["commit"] = payload.response
            await conn.emit(_audio(), _done())

    client, llm, store = _client(script, monkeypatch, CONFIRM_WAIT_S=0.2)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        ws.receive_json()
        _speak(ws)
        msgs, _ = _collect(ws, lambda j: j["type"] == "turn_complete")
    res = llm.conns[0].state["commit"]
    assert res["status"] == "refused" and "Do not read the draft again" in res["next"]
    gate = next(m for m in msgs if m["type"] == "gate")
    assert gate["decision"] == "none" and gate["heard"] == "" and store.board()["tickets"] == []


def test_open_mic_config_and_tap_confirm(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text" and "tapped Confirm" in payload:
            await conn.emit(_call("commit_action", draft_id=conn.state["draft"]))
        elif kind == "text":
            await conn.emit(_call("prepare_action", action_type="incident_log", details="Extravasation, about 10 mL, left forearm"))
        elif kind == "tool_result" and payload.name == "prepare_action":
            conn.state["draft"] = payload.response["draft_id"]
            await conn.emit(_audio(), _done())
        elif kind == "tool_result" and payload.name == "commit_action":
            conn.state["commit"] = payload.response
            await conn.emit(_audio(), _done())

    client, llm, store = _client(script, monkeypatch, ACK_DELAY_S=-1)
    with client, _ws(client, "/ws/t?mode=vad") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "log an extravasation"}))
        msgs, _ = _collect(ws, lambda j: j["type"] == "turn_complete")
        draft_id = next(m for m in msgs if m["type"] == "draft")["draft_id"]
        ws.send_text(json.dumps({"type": "confirm_tap", "draft_id": draft_id}))
        _collect(ws, lambda j: j["type"] == "committed")
    assert llm.conns[0].state["commit"]["incident_id"] == "INC-1"
    cfg = llm.requests[0].live_connect_config
    assert cfg.realtime_input_config.automatic_activity_detection.disabled is False
    assert cfg.realtime_input_config.automatic_activity_detection.silence_duration_ms == config.VAD_SILENCE_MS
    assert cfg.input_audio_transcription is not None and cfg.output_audio_transcription is not None


def test_public_link_guards(monkeypatch):
    async def script(conn, kind, payload):
        pass

    client, llm, store = _client(script, monkeypatch, ACCESS_CODE="zone3", MAX_SESSIONS=1)
    with client:
        with _ws(client, "/ws/t?mode=ptt") as ws:                                  # no code
            assert "Access code" in ws.receive_json()["message"]
        with _ws(client, "/ws/t?mode=ptt&k=wrong") as ws:
            assert ws.receive_json()["type"] == "error"
        assert llm.conns == []                                                  # refused before any model session opened
        assert client.post("/api/reset").status_code == 403 and client.post("/api/reset?k=zone3").status_code == 200
        with _ws(client, "/ws/a?mode=ptt&k=zone3") as ws1:
            assert ws1.receive_json()["type"] == "ready"
            with _ws(client, "/ws/b?mode=ptt&k=zone3") as ws2:                     # over the session cap
                assert "busy" in ws2.receive_json()["message"]


def test_session_time_limit(monkeypatch):
    async def script(conn, kind, payload):
        pass

    client, llm, store = _client(script, monkeypatch, MAX_SESSION_S=0.3)
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        assert ws.receive_json()["type"] == "ready"
        msgs, _ = _collect(ws, lambda j: j["type"] == "error")
    assert "cap spend" in msgs[-1]["message"]
    assert "session_end" in [r["event"] for r in store.audit_rows()]


def test_text_turn_silence_mode_carries_audio_inside_the_markers(monkeypatch):
    """TEXT_TURN=silence: a text turn in push-to-talk is bracketed and never without audio (API error 1007)."""
    async def script(conn, kind, payload):
        if kind == "text":
            await conn.emit(_audio(), _say("ok"), _done())

    client, llm, store = _client(script, monkeypatch, TEXT_TURN="silence")
    with client, _ws(client, "/ws/t?mode=ptt") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        _collect(ws, lambda j: j["type"] == "turn_complete")
    conn = llm.conns[0]
    kinds = [type(b).__name__ for b in conn.realtime]
    assert kinds == ["ActivityStart", "Blob", "ActivityEnd"]
    blob = conn.realtime[1]
    assert blob.mime_type == "audio/pcm;rate=16000" and len(blob.data) == 6400 and set(blob.data) == {0}
    assert any(p.text == "hello" for c in conn.contents for p in (c.parts or []))


def test_text_turn_is_never_wrapped_in_open_mic(monkeypatch):
    async def script(conn, kind, payload):
        if kind == "text":
            await conn.emit(_audio(), _done())

    client, llm, store = _client(script, monkeypatch, TEXT_TURN="silence")
    with client, _ws(client, "/ws/t?mode=vad") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        _collect(ws, lambda j: j["type"] == "turn_complete")
    assert llm.conns[0].realtime == []


def test_reply_language_is_set_per_session(monkeypatch):
    async def script(conn, kind, payload):
        pass

    client, llm, store = _client(script, monkeypatch)
    with client:
        for q in ("", "&lang=ta", "&lang=hi", "&lang=xx"):
            with _ws(client, "/ws/t?mode=ptt" + q) as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_text(json.dumps({"type": "text", "text": "hi"}))     # make sure the live session is set up
                import time as _t
                for _ in range(50):
                    if len(llm.requests) > ("", "&lang=ta", "&lang=hi", "&lang=xx").index(q):
                        break
                    _t.sleep(0.05)
    sys_txt = [str(r.config.system_instruction) for r in llm.requests]
    assert len(sys_txt) == 4
    assert "decide again on every turn" in sys_txt[0] and "Tanglish" not in sys_txt[0].split("REPLY LANGUAGE")[1][:60]
    assert "REPLY LANGUAGE for this room: Tamil" in sys_txt[1] and "decide again on every turn" not in sys_txt[1]
    assert "REPLY LANGUAGE for this room: Hindi" in sys_txt[2]
    assert "decide again on every turn" in sys_txt[3]                       # unknown value falls back to auto
    for t in sys_txt:
        assert "ROOM CARD" in t and "say it back together with the result" in t and "{" not in t
