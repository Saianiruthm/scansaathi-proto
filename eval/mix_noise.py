"""Mix one clip with scanner noise at a chosen SNR, to listen to what the model is being asked to understand.

  python -m eval.mix_noise eval/clips/ta01.wav --noise client/noise/mri.wav --snr 5 -o eval/mixed/ta01_5dB.wav
"""
import argparse

from . import audio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--noise", default="", help="real scanner recording (WAV). Omit to use the synthetic stand-in.")
    ap.add_argument("--snr", type=float, default=5)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    speech = audio.read_wav(a.clip)
    noise = audio.read_wav(a.noise) if a.noise else audio.synthetic_noise(8)
    audio.write_wav(a.out, audio.mix_at_snr(speech, noise, a.snr))
    print(f"wrote {a.out} at {a.snr:g} dB speech-band SNR ({'real recording' if a.noise else 'synthetic noise'})")


if __name__ == "__main__":
    main()
