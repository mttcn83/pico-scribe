// Keep audio on the render thread until a 40 ms packet is ready. The output
// channel stays silent. Transfer the last partial packet before acknowledging stop.
class PicoInput extends AudioWorkletProcessor {
  constructor() {
    super();
    this.size = Math.round(sampleRate / 25);
    this.samples = new Float32Array(this.size);
    this.offset = 0;
    this.done = false;
    this.port.onmessage = ({data}) => {
      if (data !== 'flush') return;
      this.done = true;
      if (this.offset) {
        const tail = this.samples.slice(0, this.offset);
        this.port.postMessage(tail, [tail.buffer]);
      }
      this.port.postMessage('done');
    };
  }

  process(inputs) {
    if (this.done) return false;
    const input = inputs[0][0];
    if (!input) return true;
    for (let i = 0; i < input.length;) {
      const n = Math.min(this.size - this.offset, input.length - i);
      this.samples.set(input.subarray(i, i + n), this.offset);
      this.offset += n;
      i += n;
      if (this.offset === this.size) {
        this.port.postMessage(this.samples, [this.samples.buffer]);
        this.samples = new Float32Array(this.size);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor('pico-input', PicoInput);
