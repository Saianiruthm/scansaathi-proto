"""Open-mic stress test: play scanner noise with nobody speaking and count how often the agent thinks it heard a turn.

  python -m eval.vad_stress --noise client/noise/mri.wav --seconds 30 --levels -30,-25,-20

In open-mic mode the server's voice activity detection decides when a turn starts. A pulsed scanner sequence has a
rhythm close to speech, so it can open turns by itself, and a false turn while the agent is talking is a false
barge-in. Levels are noise RMS in dBFS; against speech at about -20 dBFS they correspond to 10, 5 and 0 dB.
Push-to-talk needs no such test: the microphone is closed until the key is held.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import websockets

from . import audio

FRAME = 640


async def run_level(url: str, noise: np.ndarray, level_db: float, seconds: float) -> dict:
    x = np.tile(noise, int(np.ceil(seconds * audio.RATE / len(noise))))[: int(seconds * audio.RATE)]
    pcm = audio.to_pcm16(x * (10 ** (level_db / 20) / audio.rms(x)))
    out = {"level_db": level_db, "seconds": seconds, "turns": 0, "interrupts": 0, "heard": [], "agent_audio_bytes": 0, "error": ""}
    async with websockets.connect(f"{url}/ws/vadstress?mode=vad", max_size=None) as ws:
        while True:
            m = await asyncio.wait_for(ws.recv(), 15)
            if isinstance(m, str) and json.loads(m).get("type") == "ready":
                break

        async def listen():
            async for m in ws:
                if isinstance(m, bytes):
                    out["agent_audio_bytes"] += len(m)
                    continue
                j = json.loads(m)
                if j["type"] == "turn_complete":
                    out["turns"] += 1
                elif j["type"] == "interrupted":
                    out["interrupts"] += 1
                elif j["type"] == "transcript" and j["role"] == "user" and j.get("final") and j["text"].strip():
                    out["heard"].append(j["text"].strip())
                elif j["type"] == "error":
                    out["error"] = j["message"]

        listener = asyncio.create_task(listen())
        t0 = time.perf_counter()
        for i in range(0, len(pcm), FRAME * 2):
            await ws.send(pcm[i:i + FRAME * 2])
            sleep = t0 + (i // (FRAME * 2) + 1) * 0.04 - time.perf_counter()
            if sleep > 0:
                await asyncio.sleep(sleep)
        await asyncio.sleep(2.0)                 # let a turn that started near the end finish
        listener.cancel()
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8000")
    ap.add_argument("--noise", default="client/noise/mri.wav")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--levels", default="-30,-25,-20", help="noise RMS in dBFS, comma-separated")
    a = ap.parse_args()
    noise = audio.read_wav(a.noise) if Path(a.noise).exists() else audio.synthetic_noise(8)
    kind = Path(a.noise).name if Path(a.noise).exists() else "synthetic stand-in (not an MRI result)"
    print(f"open mic, noise only: {kind}, {a.seconds:.0f} s per level\n")
    print(f"{'noise dBFS':>10}{'false turns':>13}{'per minute':>12}{'interrupts':>12}   heard as speech")
    for lv in [float(s) for s in a.levels.split(",") if s.strip()]:
        r = await run_level(a.url, noise, lv, a.seconds)
        if r["error"]:
            print(f"{lv:>10.0f}   error: {r['error']}")
            continue
        heard = "; ".join(r["heard"])[:70] or "-"
        print(f"{lv:>10.0f}{r['turns']:>13}{r['turns'] * 60 / a.seconds:>12.1f}{r['interrupts']:>12}   {heard}")
    print("\nA false turn is the agent answering noise. Push-to-talk: zero by construction, the microphone is closed.")


if __name__ == "__main__":
    asyncio.run(main())
