// Plays 24 kHz PCM16 from the agent. Keeps the buffer explicit so a barge-in can flush it at once:
// audio that is already queued is exactly what makes an agent "keep talking" after it has been interrupted.
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];         // Float32Array chunks at the context sample rate
    this.head = 0;           // read offset into queue[0]
    this.playing = false;
    this.step = 24000 / sampleRate;
    this.phase = 0; this.last = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'flush') {
        this.queue = []; this.head = 0; this.phase = 0; this.last = 0;
        if (this.playing) { this.playing = false; }
        this.port.postMessage({ type: 'flushed' });
      } else if (m.pcm) {
        this.queue.push(this.resample(new Int16Array(m.pcm)));
      }
    };
  }
  resample(int16) {
    const n = Math.floor((int16.length - this.phase) / this.step);
    const out = new Float32Array(Math.max(n, 0));
    let p = this.phase;
    for (let i = 0; i < out.length; i++) {
      const i0 = Math.floor(p), frac = p - i0;
      const a = i0 === 0 ? this.last : int16[i0 - 1] / 32768, b = int16[Math.min(i0, int16.length - 1)] / 32768;
      out[i] = a + (b - a) * frac;
      p += this.step;
    }
    this.phase = p - int16.length;
    this.last = int16.length ? int16[int16.length - 1] / 32768 : this.last;
    return out;
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const cur = this.queue[0];
      const n = Math.min(out.length - i, cur.length - this.head);
      out.set(cur.subarray(this.head, this.head + n), i);
      i += n; this.head += n;
      if (this.head >= cur.length) { this.queue.shift(); this.head = 0; }
    }
    if (i > 0 && !this.playing) { this.playing = true; this.port.postMessage({ type: 'started' }); }
    if (i === 0 && this.playing) { this.playing = false; this.port.postMessage({ type: 'idle' }); }
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    return true;
  }
}
registerProcessor('player-processor', PlayerProcessor);
