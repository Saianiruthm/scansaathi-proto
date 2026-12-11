"""WAV in and out, resampling to 16 kHz mono, and mixing noise at an exact signal-to-noise ratio."""
import struct
import wave
from pathlib import Path

import numpy as np

RATE = 16000


def load_wav(path) -> tuple[np.ndarray, int]:
    """Returns (float32 mono samples in [-1, 1], sample rate). Reads PCM WAV at 8, 16, 24 or 32 bits and
    IEEE float WAV at 32 or 64 bits, mono or multi-channel, including WAVE_FORMAT_EXTENSIBLE files.
    Field recordings are often 24-bit or 32-bit, which the standard-library wave module does not read."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file. Convert it first, e.g. ffmpeg -i in.mp3 out.wav")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:           # extensible: the real format tag starts the sub-format GUID
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, ch, rate, bits = fmt
    if tag == 1 and bits == 8:
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif tag == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 24:
        b3 = np.frombuffer(data[: len(data) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b3[:, 0] | (b3[:, 1] << 8) | (b3[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / float(1 << 23)
    elif tag == 1 and bits == 32:
        x = (np.frombuffer(data[: len(data) // 4 * 4], dtype="<i4").astype(np.float64) / float(1 << 31)).astype(np.float32)
    elif tag == 3 and bits in (32, 64):
        x = np.frombuffer(data[: len(data) // (bits // 8) * (bits // 8)], dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
    else:
        raise ValueError(f"{path}: unsupported WAV encoding (format tag {tag}, {bits}-bit)")
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    return np.nan_to_num(x).astype(np.float32), rate


def resample(x: np.ndarray, rate: int, to: int) -> np.ndarray:
    if rate == to:
        return x
    n = int(round(len(x) * to / rate))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def read_wav(path) -> np.ndarray:
    """Float32 mono samples at 16 kHz in [-1, 1], from any WAV that load_wav understands."""
    x, rate = load_wav(path)
    return resample(x, rate, RATE)


def write_wav(path, x: np.ndarray, rate: int = RATE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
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
