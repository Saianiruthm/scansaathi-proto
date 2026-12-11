// Downsamples what the model will hear (input 0: mic + noise mix) to 16 kHz PCM16 in 40 ms frames.
// Input 1 is the mic alone, used only to measure the speech level for SNR calibration.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;            // fractional read position into the incoming stream
    this.prev = 0;           // last sample of the previous block, for interpolation
    this.out = new Int16Array(640);
    this.n = 0;
    this.sumMix = 0; this.sumMic = 0; this.cnt = 0;
  }
  process(inputs) {
    const mix = inputs[0] && inputs[0][0];
    const mic = inputs[1] && inputs[1][0];
    if (!mix) return true;
    for (let i = 0; i < mix.length; i++) {
      this.sumMix += mix[i] * mix[i];
      if (mic) this.sumMic += mic[i] * mic[i];
    }
    this.cnt += mix.length;
    // linear-interpolating resampler
    while (this.pos < mix.length) {
      const i0 = Math.floor(this.pos), frac = this.pos - i0;
      const a = i0 === 0 ? this.prev : mix[i0 - 1], b = mix[i0];
      let s = a + (b - a) * frac;
      s = Math.max(-1, Math.min(1, s));
      this.out[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === this.out.length) {
        const buf = this.out.buffer.slice(0);
        this.port.postMessage({ pcm: buf, rmsMix: Math.sqrt(this.sumMix / this.cnt), rmsMic: Math.sqrt(this.sumMic / this.cnt) }, [buf]);
        this.n = 0; this.sumMix = 0; this.sumMic = 0; this.cnt = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= mix.length;
    this.prev = mix[mix.length - 1];
    return true;
  }
}
registerProcessor('capture-processor', CaptureProcessor);
