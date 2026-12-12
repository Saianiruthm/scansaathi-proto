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
    return (0.15 * env * (np.sin(2 * np.pi * 600 * t) + 0.6 * np.sin(2 * np.pi * 1500 * t))).astype(np.float32)


@pytest.mark.parametrize("snr", [10, 5, 0])
@pytest.mark.parametrize("noise_kind", ["speech_band_buzz", "low_rumble_plus_buzz"])
def test_mix_hits_the_requested_snr_in_the_speech_band(snr, noise_kind):
    t = np.arange(4 * audio.RATE) / audio.RATE
    buzz = 0.2 * np.sign(np.sin(2 * np.pi * 700 * t))
    noise = (buzz if noise_kind == "speech_band_buzz" else buzz + 0.8 * np.sin(2 * np.pi * 60 * t)).astype(np.float32)
    speech = _speech()
    mixed = audio.mix_at_snr(speech, noise, snr, lead_s=0.0)
    assert np.abs(mixed).max() < 0.979                                    # not peak-normalised, so levels are comparable
    added = mixed - speech
    lo, hi = audio.SPEECH_BAND
    got = 20 * np.log10(audio.speech_rms(audio.bandpass(speech, lo, hi)) / audio.rms(audio.bandpass(added, lo, hi)))
    assert abs(got - snr) < 0.3, got
    if noise_kind == "low_rumble_plus_buzz":
        # A full-band ratio would call this condition far noisier than it is for speech: the rumble masks nothing.
        full = 20 * np.log10(audio.speech_rms(speech) / audio.rms(added))
        assert full < snr - 6


def test_full_band_snr_is_still_available():
    speech, noise = _speech(), audio.synthetic_noise(4)
    mixed = audio.mix_at_snr(speech, noise, 10, lead_s=0.0, band=None)
    assert abs(20 * np.log10(audio.speech_rms(speech) / audio.rms(mixed - speech)) - 10) < 0.3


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


def _riff(fmt_tag, bits, channels, rate, payload, extensible=False):
    import struct
    block = channels * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHH", 0xFFFE, channels, rate, rate * block, block, bits) + struct.pack("<HHI", 22, bits, 3) \
            + struct.pack("<H", fmt_tag) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    else:
        fmt = struct.pack("<HHIIHH", fmt_tag, channels, rate, rate * block, block, bits)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"LIST" + struct.pack("<I", 4) + b"INFO" + b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


@pytest.mark.parametrize("kind", ["pcm24", "pcm32", "float32", "float32_extensible", "pcm8"])
def test_loader_reads_field_recording_formats(tmp_path, kind):
    """Freesound field recordings come as 24-bit or 32-bit stereo at 44.1 kHz; the stdlib wave module rejects them."""
    rate, n = 44100, 44100
    t = np.arange(n) / rate
    left, right = 0.5 * np.sin(2 * np.pi * 1000 * t), 0.5 * np.sin(2 * np.pi * 1000 * t)
    st = np.stack([left, right], axis=1)
    if kind == "pcm24":
        v = (st * (1 << 23)).astype(np.int32).reshape(-1)
        payload = b"".join(int(s).to_bytes(3, "little", signed=True) for s in v)
        raw = _riff(1, 24, 2, rate, payload)
    elif kind == "pcm32":
        raw = _riff(1, 32, 2, rate, (st * (1 << 31)).astype("<i4").tobytes())
    elif kind == "pcm8":
        raw = _riff(1, 8, 2, rate, ((st * 127) + 128).astype(np.uint8).tobytes())
    else:
        raw = _riff(3, 32, 2, rate, st.astype("<f4").tobytes(), extensible=kind.endswith("extensible"))
    p = tmp_path / f"{kind}.wav"
    p.write_bytes(raw)
    x, got_rate = audio.load_wav(p)
    assert got_rate == rate and len(x) == n
    assert abs(float(np.sqrt((x ** 2).mean())) - 0.5 / np.sqrt(2)) < (0.01 if kind != "pcm8" else 0.02)
    y = audio.read_wav(p)
    assert len(y) == 16000 and abs(float(np.abs(y).max()) - 0.5) < 0.03


def test_prep_noise_makes_a_clean_loop(tmp_path, monkeypatch):
    import sys
    from eval import prep_noise
    rate = 44100
    t = np.arange(rate * 6) / rate
    src = (0.3 * np.sign(np.sin(2 * np.pi * 900 * t)) * ((t * 9) % 1 < 0.7) + 0.05).astype("<f4")     # gated buzz with DC offset
    (tmp_path / "rec.wav").write_bytes(_riff(3, 32, 1, rate, src.tobytes()))
    out = tmp_path / "mri.wav"
    monkeypatch.setattr(sys, "argv", ["prep_noise", str(tmp_path / "rec.wav"), "-o", str(out), "--start", "1", "--seconds", "4"])
    prep_noise.main()
    x, r = audio.load_wav(out)
    assert r == rate and abs(len(x) / rate - 3.95) < 0.01                      # 4 s minus the 50 ms crossfade
    assert abs(float(np.abs(x).max()) - 0.7) < 0.01 and abs(float(x.mean())) < 0.01
    faded = prep_noise.make_loop(np.linspace(-1, 1, rate * 2, dtype=np.float32), rate)
    assert abs(float(faded[0]) - float(faded[-1])) < 0.01                       # end meets start: no click at the seam
    assert abs(float(np.linspace(-1, 1, rate * 2)[-1]) - (-1.0)) > 1.9          # the raw ramp would have jumped by 2


def test_vad_stress_counts_false_turns(server):
    """Noise only, open mic: every turn the agent takes is a false trigger."""
    from eval.vad_stress import run_level

    async def script(conn, kind, payload):
        if kind == "audio_chunk" and payload in (25, 50):                 # the stand-in "hears speech" twice
            await conn.emit(_heard("hmm"), _audio(), _done())

    object.__setattr__(server, "script", script)
    r = asyncio.run(run_level(f"ws://127.0.0.1:{PORT}", audio.synthetic_noise(4), -25, 2.4))
    assert r["error"] == "" and r["turns"] == 2 and r["heard"] == ["hmm", "hmm"] and r["agent_audio_bytes"] > 0
    blobs = [b for b in server.conns[-1].realtime if hasattr(b, "data")]
    sent = np.frombuffer(b"".join(b.data for b in blobs), dtype="<i2").astype(np.float32) / 32768
    assert abs(20 * np.log10(audio.rms(sent)) - (-25)) < 0.5              # the level asked for is the level sent
    assert not any(type(b).__name__.startswith("Activity") for b in server.conns[-1].realtime)   # open mic: no markers
