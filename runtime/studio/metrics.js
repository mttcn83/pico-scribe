import {rate} from './speech.js';

// One meter per take. A preview reprocesses the beginning of its phrase,
// and consecutive phrases can share context. The queue only moves forward
// in the source recording, so a single frontier covers all three cases.
export class InferenceMeter {
  end = 0;
  samples = 0;
  ms = 0;

  start(batch, now = performance.now()) {
    // Save lengths before portable inference transfers the audio buffers.
    let end = this.end, samples = 0;
    for (const segment of batch) {
      const right = segment.start + segment.audio.length;
      samples += Math.max(0, right - Math.max(segment.start, end));
      end = Math.max(end, right);
    }
    return {now, samples, end};
  }

  complete(request, now = performance.now()) {
    const elapsed = now - request.now;
    if (!Number.isFinite(elapsed) || elapsed <= 0) return;
    this.ms += elapsed;
    this.samples += request.samples;
    this.end = request.end;
  }

  get speed() {
    return this.ms && this.samples ? 1000 * this.samples / (rate * this.ms) : null;
  }
}

export function formatSpeed(value) {
  if (!Number.isFinite(value) || value <= 0) return '—';
  if (value < .01) return '<0.01×';
  return value.toFixed(value < 10 ? 2 : 1) + '×';
}

export function formatMemory(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes < 100000) return '<0.1 MB';
  return (bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0) + ' MB';
}
