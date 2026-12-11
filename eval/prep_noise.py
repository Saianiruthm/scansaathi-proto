"""Turn a field recording into the noise file the console and the eval harness use.

  python -m eval.prep_noise path/to/recording.wav -o client/noise/mri.wav --start 2 --seconds 30

Downmixes to mono, takes a segment, makes it loop without a click (short crossfade between its end and its start),
normalises the peak, and writes 16-bit WAV at the source sample rate. A 30 s segment at 44.1 kHz is about 2.6 MB.
"""
import argparse

import numpy as np

from . import audio


def make_loop(x: np.ndarray, rate: int, fade_s: float = 0.05) -> np.ndarray:
    """Blend the tail into the head so the segment can repeat seamlessly."""
    n = int(fade_s * rate)
    if len(x) <= 4 * n:
        return x
    body, tail = x[:-n].copy(), x[-n:]
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)
    body[:n] = body[:n] * np.sin(t) + tail * np.cos(t)        # equal-power crossfade
    return body


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="WAV recording: 8, 16, 24 or 32-bit PCM, or 32-bit float; any sample rate; mono or stereo")
    ap.add_argument("-o", "--out", default="client/noise/mri.wav")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip at the beginning")
    ap.add_argument("--seconds", type=float, default=30.0, help="length of the segment to keep")
    a = ap.parse_args()
    x, rate = audio.load_wav(a.source)
    total = len(x) / rate
    seg = x[int(a.start * rate): int((a.start + a.seconds) * rate)]
    if len(seg) < rate:
        raise SystemExit(f"Segment is shorter than one second (recording is {total:.1f} s). Lower --start or --seconds.")
    seg = make_loop(seg - float(seg.mean()), rate)
    peak = float(np.abs(seg).max()) or 1.0
    seg = (seg / peak * 0.7).astype(np.float32)               # about -3 dBFS
    audio.write_wav(a.out, seg, rate)
    print(f"source: {total:.1f} s at {rate} Hz  ->  {a.out}: {len(seg) / rate:.1f} s mono 16-bit at {rate} Hz, "
          f"{len(seg) * 2 / 1e6:.1f} MB, loops cleanly")


if __name__ == "__main__":
    main()
