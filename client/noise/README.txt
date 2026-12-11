Scanner noise for the console mixer and the eval harness.

Place an MRI scanner recording here as mri.wav (mri.mp3 or mri.ogg also work). The console then shows
"noise: recording (mri.wav)" and mixes it into what the model hears at 10, 5 or 0 dB signal-to-noise ratio.
The eval harness takes the same file:

    python -m eval.replay --noise client/noise/mri.wav

Recordings are not committed to the repository; record the source and licence of the file used alongside any
reported results. Without a file the console falls back to a synthetic buzz, which is a wiring check, not evidence.
