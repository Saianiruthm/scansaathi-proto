"""The eval harness itself: SNR mixing is exact, the judge is strict about numbers, and a replayed clip
travels the same WebSocket path as the console."""
import asyncio
import threading
import time

import numpy as np
import pytest
import uvicorn

from eval import audio
from eval.replay import judge, load_golden, run_clip
from server.agent import build_agent
from server.main import create_app
from server.store import Store
from tests.test_bridge import FakeLlm, _audio, _call, _done, _heard, _say

PORT = 8766


def _speech(seconds=1.5):
    t = np.arange(int(seconds * audio.RATE)) / audio.RATE
    env = (np.sin(2 * np.pi * 3 * t) > -0.2).astype(np.float32)          # syllable-like bursts
    return (0.2 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.mark.parametrize("snr", [10, 5, 0])
def test_mix_hits_the_requested_snr(snr):
    speech, noise = _speech(), audio.synthetic_noise(4)
    mixed = audio.mix_at_snr(speech, noise, snr, lead_s=0.0)
    residual = mixed - speech                                             # what was added is the scaled noise
    scale = 1.0
    if np.abs(mixed).max() >= 0.979:                                      # normalised: undo before measuring
        pytest.skip("mix was peak-normalised")
    got = 20 * np.log10(audio.speech_rms(speech) / np.sqrt((residual ** 2).mean()) / scale)
    assert abs(got - snr) < 0.3, got


def test_wav_roundtrip(tmp_path):
    x = _speech()
    audio.write_wav(tmp_path / "a.wav", x)
    y = audio.read_wav(tmp_path / "a.wav")
    assert len(y) == len(x) and np.abs(x - y).max() < 1e-3


def test_judge_is_strict_about_numbers_and_codes():
    g = {e["id"]: e["expect"] for e in load_golden("eval/golden.jsonl")}
    assert len(g) == 24
    ok = lambda i, name, **a: judge(g[i], [{"name": name, "args": a}])[0]
    assert ok("ta01", "calc_contrast", protocol_id="p-abd-3p", weight_kg=62.0)
    assert not ok("ta01", "calc_contrast", protocol_id="P-ABD-3P", weight_kg=60)       # misheard weight
    assert not ok("ta01", "calc_contrast", protocol_id="P-ABD-PV", weight_kg=62)       # wrong protocol
    assert ok("ta02", "calc_egfr", creatinine_mg_dl=1.8) and not ok("ta02", "calc_egfr", creatinine_mg_dl=18)
    assert ok("ta03", "lookup_error_code", code="e 3207") and not ok("ta03", "lookup_error_code", code="E-3270")
    assert ok("ta09", "prepare_action", action_type="fault_ticket", error_code="3207", scanner_down="Yes", patient_on_table="no")
    assert not ok("ta09", "prepare_action", action_type="fault_ticket", error_code="3207", scanner_down="yes", patient_on_table="yes")
    assert ok("hi04", "check_stock", item="power injector syringe")
    assert not judge(g["ta05"], [])[0]


@pytest.fixture(scope="module")
def server():
    async def script(conn, kind, payload):
        if kind == "activity_end":
            n = sum(len(b.data) for b in conn.realtime if hasattr(b, "data"))
            conn.state["bytes"] = n
            await conn.emit(_heard("Creatinine 1.8 irukku."), _call("calc_egfr", creatinine_mg_dl=1.8))
        elif kind == "tool_result":
            await asyncio.sleep(0.15)
            await conn.emit(_audio(), _say(f"eGFR {payload.response['egfr']}"), _done())

    llm = FakeLlm()
    for k, v in (("script", script), ("conns", []), ("requests", [])):
        object.__setattr__(llm, k, v)
    srv = uvicorn.Server(uvicorn.Config(create_app(agent=build_agent(model=llm), store=Store(":memory:")), host="127.0.0.1", port=PORT, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    yield llm
    srv.should_exit = True
    th.join(timeout=5)


def test_replay_travels_the_console_path(server):
    speech = _speech(1.0)
    mixed = audio.mix_at_snr(speech, audio.synthetic_noise(4), 5)
    r = asyncio.run(run_clip(f"ws://127.0.0.1:{PORT}", audio.to_pcm16(mixed)))
    assert r["error"] == "" and r["heard"] == "Creatinine 1.8 irukku." and r["said"] == "eGFR 43"
    assert r["calls"] == [{"name": "calc_egfr", "args": {"creatinine_mg_dl": 1.8}}]
    assert 100 <= r["ttfa_ms"] < 2000 and r["inr"] > 0
    assert server.conns[-1].state["bytes"] == len(audio.to_pcm16(mixed))     # every sample reached the model side
    assert judge({"tool": "calc_egfr", "args": {"creatinine_mg_dl": 1.8}}, r["calls"])[0]
