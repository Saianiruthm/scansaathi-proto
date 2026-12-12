"""Replay recorded utterances through the same WebSocket path the console uses, at several noise levels.

  python -m eval.replay --snr clean,10,5,0

For every clip and noise level it opens a fresh push-to-talk session, streams the audio in real time, and records:
what the model heard, which tool it called with which arguments, time from end of speech to first audio byte,
and the measured session cost. Results go to eval/results.csv with a summary by language and noise level.
Text-only evals cannot see misheard numbers, clipped turns or late barge-in. This can.
"""
import argparse
import asyncio
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import websockets

from . import audio

FRAME = 640  # samples per 40 ms frame at 16 kHz
DEFAULT_NOISE = ["client/noise/mri.wav", "eval/noise/t1_3d.wav"]


def load_golden(path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _norm_code(s) -> str:
    digits = "".join(c for c in str(s) if c.isdigit())
    return f"E-{digits.zfill(4)}" if digits else ""


def _yn(v) -> str:
    v = str(v).strip().lower()
    return "yes" if v in ("yes", "y", "true", "1") else "no" if v in ("no", "n", "false", "0") else v


def judge(expect: dict, calls: list[dict]) -> tuple[bool, str]:
    """Did any call match the expected tool and arguments? Returns (ok, reason)."""
    cands = [c for c in calls if c["name"] == expect["tool"]]
    if not cands:
        return False, f"expected {expect['tool']}, got {[c['name'] for c in calls] or 'no tool call'}"
    why = ""
    for c in cands:
        a, ok = c.get("args") or {}, True
        for k, v in (expect.get("args") or {}).items():
            got = a.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    if abs(float(got) - float(v)) > 1e-6:
                        ok, why = False, f"{k}: expected {v}, got {got}"
                except (TypeError, ValueError):
                    ok, why = False, f"{k}: expected {v}, got {got}"
            elif k in ("scanner_down", "patient_on_table"):
                if _yn(got) != v:
                    ok, why = False, f"{k}: expected {v}, got {got}"
            elif str(got).strip().upper() != str(v).upper():
                ok, why = False, f"{k}: expected {v}, got {got}"
        for k, v in (expect.get("contains") or {}).items():
            if v.lower() not in str(a.get(k, "")).lower():
                ok, why = False, f"{k}: expected to contain {v!r}, got {a.get(k)!r}"
        if "code" in expect and _norm_code(a.get("code") or a.get("error_code")) != expect["code"]:
            ok, why = False, f"code: expected {expect['code']}, got {a.get('code') or a.get('error_code')}"
        if ok:
            return True, ""
    return False, why


async def run_clip(url: str, pcm: bytes, timeout: float = 25.0) -> dict:
    out = {"heard": "", "said": "", "calls": [], "ttfa_ms": None, "inr": None, "error": ""}
    async with websockets.connect(f"{url}/ws/eval?mode=ptt", max_size=None) as ws:
        while True:  # wait for ready
            m = await asyncio.wait_for(ws.recv(), 15)
            if isinstance(m, str) and json.loads(m).get("type") == "ready":
                break
        await ws.send(json.dumps({"type": "activity_start"}))
        t0 = time.perf_counter()
        for i in range(0, len(pcm), FRAME * 2):          # paced like a live microphone
            await ws.send(pcm[i:i + FRAME * 2])
            sleep = t0 + (i // (FRAME * 2) + 1) * 0.04 - time.perf_counter()
            if sleep > 0:
                await asyncio.sleep(sleep)
        await ws.send(json.dumps({"type": "activity_end"}))
        t_eos = time.perf_counter()
        deadline = t_eos + timeout
        done_at = None
        while time.perf_counter() < (done_at or deadline):
            try:
                m = await asyncio.wait_for(ws.recv(), max(0.05, (done_at or deadline) - time.perf_counter()))
            except asyncio.TimeoutError:
                break
            if isinstance(m, bytes):
                if out["ttfa_ms"] is None:
                    out["ttfa_ms"] = round((time.perf_counter() - t_eos) * 1000)
                continue
            j = json.loads(m)
            if j["type"] == "transcript":
                key = "heard" if j["role"] == "user" else "said"
                out[key] = j["text"] if j.get("final") else out[key] + j["text"]
            elif j["type"] == "tool":
                out["calls"].append({"name": j["name"], "args": j.get("args") or {}})
            elif j["type"] == "usage":
                out["inr"] = j["inr"]
            elif j["type"] == "error":
                out["error"] = j["message"]
                break
            elif j["type"] == "turn_complete":
                done_at = time.perf_counter() + 0.6       # let the usage report and late transcript land
    return out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8000")
    ap.add_argument("--golden", default="eval/golden.jsonl")
    ap.add_argument("--clips", default="eval/clips", help="folder with <id>.wav recordings")
    ap.add_argument("--noise", default="", help="scanner recordings (WAV), comma-separated. Default: the recordings in the "
                                                "repository if present, otherwise the synthetic stand-in.")
    ap.add_argument("--snr", default="clean,10,5,0")
    ap.add_argument("--out", default="eval/results.csv")
    ap.add_argument("--only", default="", help="comma-separated clip ids")
    a = ap.parse_args()

    golden = load_golden(a.golden)
    only = set(filter(None, a.only.split(",")))
    cases = [g for g in golden if (Path(a.clips) / f"{g['id']}.wav").exists() and (not only or g["id"] in only)]
    if not cases:
        raise SystemExit(f"No clips found in {a.clips}. Record them at http://localhost:8000/record and save them as <id>.wav.")
    paths = [p.strip() for p in a.noise.split(",") if p.strip()] or [p for p in DEFAULT_NOISE if Path(p).exists()]
    noises = {Path(p).stem: audio.read_wav(p) for p in paths} or {"synthetic": audio.synthetic_noise(8)}
    levels = [s.strip() for s in a.snr.split(",") if s.strip()]
    conditions = ([("-", "clean")] if "clean" in levels else []) + [(nz, lv) for nz in noises for lv in levels if lv != "clean"]
    print(f"{len(cases)} clips x {len(conditions)} conditions, noise: {', '.join(noises)}, "
          f"SNR measured in the {audio.SPEECH_BAND[0]:.0f}-{audio.SPEECH_BAND[1]:.0f} Hz band, server: {a.url}\n")

    rows = []
    for g in cases:
        speech = audio.read_wav(Path(a.clips) / f"{g['id']}.wav")
        for nz, lv in conditions:
            x = speech if lv == "clean" else audio.mix_at_snr(speech, noises[nz], float(lv))
            try:
                r = await run_clip(a.url, audio.to_pcm16(x))
            except Exception as e:  # keep going: one bad session should not lose the run
                r = {"heard": "", "said": "", "calls": [], "ttfa_ms": None, "inr": None, "error": f"{type(e).__name__}: {e}"}
            ok, why = judge(g["expect"], r["calls"]) if not r["error"] else (False, r["error"])
            rows.append({"id": g["id"], "lang": g["lang"], "noise": nz, "snr": lv, "ok": int(ok), "why": why, "ttfa_ms": r["ttfa_ms"],
                         "inr": r["inr"], "heard": r["heard"], "calls": json.dumps(r["calls"], ensure_ascii=False), "said": r["said"]})
            print(f"{g['id']} {nz:>10} {lv:>5}  {'PASS' if ok else 'FAIL'}  first audio {r['ttfa_ms']} ms  heard: {r['heard'][:60]!r}  {why}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"\n{'noise':<11}{'snr':>6}  {'lang':<7}{'n':>4}{'tool+args':>11}{'p50 ms':>8}{'p95 ms':>8}{'INR/query':>11}")
    for nz, lv in conditions:
        for lang in sorted({r["lang"] for r in rows}):
            sel = [r for r in rows if r["lang"] == lang and r["snr"] == lv and r["noise"] == nz]
            if not sel:
                continue
            tt = [r["ttfa_ms"] for r in sel if r["ttfa_ms"] is not None]
            inr = [r["inr"] for r in sel if r["inr"] is not None]
            acc = 100 * sum(r["ok"] for r in sel) / len(sel)
            print(f"{nz:<11}{lv:>6}  {lang:<7}{len(sel):>4}{acc:>10.0f}%{str(pct(tt, 50)):>8}{str(pct(tt, 95)):>8}{(f'{statistics.mean(inr):.2f}' if inr else '-'):>11}")
    if "synthetic" in noises:
        print("\nNoise was the synthetic stand-in: these are not MRI results.")
    print(f"\nrows written to {a.out}. First audio here is end of speech to first audio byte at the client socket (no playback buffer).")


if __name__ == "__main__":
    asyncio.run(main())
