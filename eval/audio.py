"""WAV in and out, resampling to 16 kHz mono, and mixing noise at an exact signal-to-noise ratio."""
import wave
from pathlib import Path

import numpy as np

RATE = 16000


def read_wav(path) -> np.ndarray:
    """Returns float32 mono samples at 16 kHz in [-1, 1]. Accepts 16-bit PCM WAV at any rate, mono or stereo."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM WAV (got {8 * w.getsampwidth()}-bit). Re-export as 16-bit.")
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != RATE:
        n = int(round(len(x) * RATE / rate))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(path, x: np.ndarray):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(to_pcm16(x))


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def speech_rms(x: np.ndarray) -> float:
    """RMS over frames that contain speech (above -40 dBFS), so leading and trailing silence does not dilute it."""
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    r = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    voiced = r[r > 0.01]
    return float(np.sqrt((voiced ** 2).mean())) if len(voiced) else float(np.sqrt((x ** 2).mean() + 1e-12))


def synthetic_noise(seconds: float, seed: int = 7) -> np.ndarray:
    """Stand-in for a scanner (gated 1 kHz buzz, low thump, hiss). Use a real recording for reported numbers."""
    t = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    gate = np.where((t * 11) % 1 < 0.72, 1.0, 0.08)
    buzz = np.sign(np.sin(2 * np.pi * 1040 * t)) * 0.5 + np.sin(2 * np.pi * 2080 * t) * 0.25
    thump = np.sin(2 * np.pi * 62 * t) * np.where((t * 1.1) % 1 < 0.25, 0.5, 0.1)
    return (0.5 * gate * buzz + 0.3 * thump + 0.12 * rng.uniform(-1, 1, len(t))).astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, lead_s: float = 0.2) -> np.ndarray:
    """speech + noise scaled so that speech RMS / noise RMS equals snr_db. Noise also covers a short lead-in."""
    pad = np.concatenate([np.zeros(int(lead_s * RATE), np.float32), speech])
    reps = int(np.ceil(len(pad) / len(noise)))
    n = np.tile(noise, reps)[: len(pad)]
    gain = speech_rms(speech) / (float(np.sqrt((n ** 2).mean() + 1e-12)) * 10 ** (snr_db / 20))
    out = pad + gain * n
    peak = float(np.abs(out).max())
    return (out / peak * 0.98).astype(np.float32) if peak > 0.98 else out.astype(np.float32)
