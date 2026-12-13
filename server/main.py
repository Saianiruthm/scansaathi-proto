"""FastAPI app: serves the console client and bridges its WebSocket to an ADK Live session.

Run:  python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
"""
import asyncio
import json
import logging
import time
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

from . import agent as agent_mod
from . import config, runtime, tools
from .store import Store

log = logging.getLogger("scansaathi")
APP_NAME = "scansaathi"


def build_run_config(mode: str) -> RunConfig:
    in_tx = types.AudioTranscriptionConfig(custom_vocabulary=config.VOCAB) if config.TRANSCRIBE_VOCAB else types.AudioTranscriptionConfig()
    if mode == "ptt":
        # Push-to-talk: the client marks the turn with activityStart / activityEnd. No silence window is paid.
        rt_in = types.RealtimeInputConfig(automatic_activity_detection=types.AutomaticActivityDetection(disabled=True))
    else:
        # Open mic: server VAD, slow to trigger so room noise does not cut the agent off.
        rt_in = types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False, start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
                silence_duration_ms=config.VAD_SILENCE_MS),
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS)
    kw = dict(streaming_mode=StreamingMode.BIDI, response_modalities=["AUDIO"], input_audio_transcription=in_tx,
              output_audio_transcription=types.AudioTranscriptionConfig(), realtime_input_config=rt_in)
    if config.SESSION_RESUMPTION:
        kw["session_resumption"] = types.SessionResumptionConfig()
    if config.VOICE:
        kw["speech_config"] = types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=config.VOICE)))
    return RunConfig(**kw)


def _add_usage(rt: runtime.SessionRT, um) -> None:
    """Accumulate billed tokens by modality. ADK hands back the generate-content usage type (candidates_*),
    the raw Live API uses response_*; accept both."""
    def by_modality(details):
        out = {}
        for d in details or []:
            name = getattr(d.modality, "name", str(d.modality))
            out[name] = out.get(name, 0) + (d.token_count or 0)
        return out

    def field(*names):
        for n in names:
            v = getattr(um, n, None)
            if v:
                return v
        return None

    p = by_modality(field("prompt_tokens_details"))
    r = by_modality(field("response_tokens_details", "candidates_tokens_details"))
    u = rt.usage
    if p or r:
        u["audio_in"] += p.get("AUDIO", 0)
        u["text_in"] += sum(v for k, v in p.items() if k != "AUDIO") + (field("tool_use_prompt_token_count") or 0)
        u["audio_out"] += r.get("AUDIO", 0)
        u["text_out"] += sum(v for k, v in r.items() if k != "AUDIO") + (field("thoughts_token_count") or 0)
    else:  # no per-modality split reported: price conservatively as text in, audio out
        u["text_in"] += field("prompt_token_count") or 0
        u["audio_out"] += field("response_token_count", "candidates_token_count") or 0
    u["reports"] += 1


def create_app(agent=None, store: Store | None = None) -> FastAPI:
    app = FastAPI(title="ScanSaathi")
    store = store or Store(config.DB_PATH)
    tools.STORE = store
    the_agent = agent or agent_mod.build_agent()
    sessions = InMemorySessionService()
    runner = Runner(app_name=APP_NAME, agent=the_agent, session_service=sessions)
    live: dict[str, runtime.SessionRT] = {}

    def broadcast_board():
        board = store.board()
        for rt in list(live.values()):
            rt.push({"type": "board", "board": board})

    store.subscribe(broadcast_board)
    app.state.store, app.state.live = store, live

    # ------------------------------------------------------------------ http
    @app.get("/")
    async def index():
        return FileResponse(config.CLIENT_DIR / "index.html")

    @app.get("/record")
    async def record():
        return FileResponse(config.CLIENT_DIR / "record.html")

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/api/config")
    async def api_config():
        return {"model": getattr(the_agent.model, "model", the_agent.model) if not isinstance(the_agent.model, str) else the_agent.model,
                "backend": config.backend(), "room": config.ROOM_NAME, "confirm_gate": config.CONFIRM_GATE,
                "price": config.PRICE, "fx_inr": config.FX_INR,
                "noise_file": next((f.name for f in sorted((config.CLIENT_DIR / "noise").glob("mri.*"))
                                    if f.suffix.lower() in (".wav", ".mp3", ".ogg", ".m4a", ".flac")), None)}

    @app.get("/api/board")
    async def api_board():
        return store.board()

    @app.post("/api/reset")
    async def api_reset(k: str = ""):
        if config.ACCESS_CODE and k != config.ACCESS_CODE:
            return JSONResponse({"ok": False, "error": "access code required"}, status_code=403)
        store.reset()
        return {"ok": True}

    @app.get("/api/audit")
    async def api_audit(session: str | None = None):
        return store.audit_rows(session)

    @app.get("/api/golden")
    async def api_golden():
        path = config.EVAL_DIR / "golden.jsonl"
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []
        return JSONResponse(rows)

    app.mount("/static", StaticFiles(directory=config.CLIENT_DIR), name="static")

    # ------------------------------------------------------------- websocket
    @app.websocket("/ws/{client_id}")
    async def ws_endpoint(ws: WebSocket, client_id: str, mode: str = "ptt", k: str = "", lang: str = "auto"):
        await ws.accept()
        refusal = None
        if config.ACCESS_CODE and k != config.ACCESS_CODE:
            refusal = "Access code missing or wrong. Open the link exactly as it was shared, including ?k=..."
        elif len(live) >= config.MAX_SESSIONS:
            refusal = "The demo is busy (session limit reached). Try again in a minute."
        if refusal:                                   # refuse before any model session is opened
            await ws.send_text(json.dumps({"type": "error", "message": refusal}))
            await ws.close(code=4403)
            return
        mode = "vad" if mode == "vad" else "ptt"
        sid = f"{client_id}-{uuid.uuid4().hex[:6]}"
        loop = asyncio.get_running_loop()
        rt = runtime.SessionRT(sid, loop=loop, mode=mode)
        runtime.SESSIONS[sid] = rt
        live[sid] = rt
        lang = lang if lang in agent_mod.LANGUAGES else "auto"
        await sessions.create_session(app_name=APP_NAME, user_id=client_id, session_id=sid, state={"reply_lang": lang})
        queue = LiveRequestQueue()
        rt.live_queue = queue
        store.audit(sid, "session_start", {"mode": mode, "lang": lang, "backend": config.backend()})
        send_lock = asyncio.Lock()

        async def send_json(msg: dict):
            async with send_lock:
                await ws.send_text(json.dumps(msg, default=str))

        await send_json({"type": "ready", "session": sid, "mode": mode, "backend": config.backend(), "board": store.board()})

        def inject(text: str, _tries: int = 0):
            """Send a text turn (typed text or a system event) into the live session."""
            if rt.ptt_active and _tries < 20:            # the tech is mid-utterance: wait for the release
                loop.call_later(0.5, inject, text, _tries + 1)
                return
            wrap = mode == "ptt" and config.TEXT_TURN == "silence"
            if wrap:
                queue.send_activity_start()
                queue.send_realtime(types.Blob(data=b"\x00" * 6400, mime_type="audio/pcm;rate=16000"))
            queue.send_content(types.Content(role="user", parts=[types.Part(text=text)]))
            if wrap:
                queue.send_activity_end()

        rt.inject = inject

        async def upstream():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    queue.send_realtime(types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000"))
                    continue
                try:
                    data = json.loads(msg.get("text") or "{}")
                except json.JSONDecodeError:
                    continue
                kind = data.get("type")
                if kind == "activity_start" and mode == "ptt":
                    rt.ptt_active = True
                    rt.mark_ptt_start()
                    queue.send_activity_start()
                elif kind == "activity_end" and mode == "ptt":
                    queue.send_activity_end()
                    rt.ptt_active = False
                elif kind == "text" and data.get("text"):
                    rt.add_user_text(data["text"], typed=True)
                    inject(data["text"])
                elif kind == "confirm_tap" and data.get("draft_id") in rt.drafts:
                    rt.tap_confirmed.add(data["draft_id"])
                    store.audit(sid, "confirm_tap", {"draft_id": data["draft_id"]})
                    inject(f"SYSTEM EVENT (not spoken by the tech): the tech tapped Confirm on the console for draft {data['draft_id']}. Call commit_action now.")
                elif kind == "cancel_tap" and data.get("draft_id") in rt.drafts:
                    inject(f"SYSTEM EVENT (not spoken by the tech): the tech tapped Cancel for draft {data['draft_id']}. Call cancel_action now.")
                elif kind == "metrics":
                    store.audit(sid, "client_metrics", {k: v for k, v in data.items() if k != "type"})

        async def downstream():
            async for event in runner.run_live(user_id=client_id, session_id=sid, live_request_queue=queue,
                                               run_config=build_run_config(mode)):
                if event.error_code or event.error_message:
                    await send_json({"type": "error", "message": f"{event.error_code or ''} {event.error_message or ''}".strip()})
                tx = event.input_transcription
                if tx and tx.text:
                    rt.add_user_text(tx.text, final=bool(tx.finished))
                    await send_json({"type": "transcript", "role": "user", "text": tx.text, "final": bool(tx.finished)})
                tx = event.output_transcription
                if tx and tx.text:
                    await send_json({"type": "transcript", "role": "agent", "text": tx.text, "final": bool(tx.finished)})
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.inline_data and part.inline_data.data and (part.inline_data.mime_type or "").startswith("audio/"):
                            async with send_lock:
                                await ws.send_bytes(part.inline_data.data)
                        elif part.function_call:
                            await send_json({"type": "tool_call", "name": part.function_call.name, "args": part.function_call.args})
                if event.interrupted:
                    rt.mark_turn_end()
                    await send_json({"type": "interrupted"})
                if event.turn_complete:
                    rt.mark_turn_end()
                    await send_json({"type": "turn_complete"})
                if event.usage_metadata:
                    _add_usage(rt, event.usage_metadata)
                    await send_json({"type": "usage", **rt.usage, **rt.cost()})

        async def ui_pump():
            while True:
                await send_json(await rt.ui.get())

        async def time_limit():
            await asyncio.sleep(config.MAX_SESSION_S)
            await send_json({"type": "error", "message": f"Session ended after {config.MAX_SESSION_S:.0f} s to cap spend. Reconnect to continue."})

        tasks = [asyncio.create_task(c()) for c in (upstream, downstream, ui_pump, time_limit)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    log.exception("session %s failed", sid, exc_info=exc)
                    try:
                        await send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                    except Exception:
                        pass
        finally:
            # Everything that must happen is synchronous and comes first, so it still runs if this task is
            # cancelled mid-teardown (server shutdown, abrupt disconnect). A session left in `live` would count
            # against MAX_SESSIONS forever.
            live.pop(sid, None)
            runtime.SESSIONS.pop(sid, None)
            rt.inject = None
            queue.close()
            for t in tasks:
                t.cancel()
            store.audit(sid, "session_end", {"usage": rt.usage, "cost": rt.cost(), "seconds": round(time.time() - rt.created, 1),
                                             "tool_calls": len(rt.tool_calls)})
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await ws.close()
            except Exception:
                pass

    return app


app = create_app()
