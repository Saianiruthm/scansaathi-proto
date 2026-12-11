Scanner noise for the console mixer and the eval harness.

mri.wav is derived from "MRI - TIRM - turbo inversion recovery magnitude.wav" by solidphase
https://freesound.org/people/solidphase/sounds/442834/
Licence: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/
Changes: trimmed to a 30 s segment, downmixed to mono, crossfaded to loop, peak-normalised, converted to 16-bit.

It is produced from the original download with:

    python -m eval.prep_noise path/to/recording.wav -o client/noise/mri.wav --start 2 --seconds 30

The console shows "noise: recording (mri.wav)" and mixes it into what the model hears at 10, 5 or 0 dB
signal-to-noise ratio. The eval harness takes the same file:

    python -m eval.replay --noise client/noise/mri.wav

Without the file the console falls back to a synthetic buzz, which is a wiring check, not evidence.
If a different recording is used, update the credit above and in README.md.
