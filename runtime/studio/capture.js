import {rate} from './speech.js';

export const maxSeconds = 10 * 60;
const maxFileSize = 32 * 1024 * 1024;

// Fractional phase low-pass resampler. Work at the device's preferred rate so
// mobile audio drivers do not have to open a second 16 kHz context. The FIR
// carries its history and fractional position across Worklet message boundaries.
export class Downsampler {
  constructor(sourceRate, receive) {
    this.receive = receive;
    this.ratio = sourceRate / rate;
    this.phase = 0;
    this.half = Math.max(16, Math.ceil(this.ratio * 10));
    this.history = new Float32Array(this.half);
    this.filters = [];
    const cutoff = .91 / Math.max(1, this.ratio);
    const sinc = x => Math.abs(x) < 1e-8 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    if (this.ratio === 1) return;
    for (let p = 0; p <= 64; ++p) {
      const weights = Float32Array.from({length: 2 * this.half}, (_, i) => {
        const x = i + 1 - this.half - p / 64;
        return cutoff * sinc(x * cutoff) * sinc(x / this.half);
      });
      const sum = weights.reduce((a, b) => a + b, 0);
      this.filters.push(weights.map(x => x / sum));
    }
  }

  write(chunk) {
    if (this.ratio === 1) { this.receive(chunk); return; }
    const input = new Float32Array(this.history.length + chunk.length);
    input.set(this.history);
    input.set(chunk, this.history.length);
    const out = new Float32Array(Math.ceil(input.length / this.ratio) + 1);
    let i = 0;
    while (this.phase + this.half * 2 < input.length) {
      const start = Math.floor(this.phase);
      const filter = this.filters[Math.round((this.phase - start) * 64)];
      let x = 0;
      for (let k = 0; k < filter.length; k++) x += filter[k] * input[start + k + 1];
      out[i++] = Math.max(-1, Math.min(1, x));
      this.phase += this.ratio;
    }
    const consumed = Math.min(input.length, Math.floor(this.phase));
    this.history = input.slice(consumed);
    this.phase -= consumed;
    if (i) this.receive(out.subarray(0, i));
  }

  finish() {
    if (this.ratio !== 1) this.write(new Float32Array(this.half));
  }
}

function release(stream) {
  for (const track of stream?.getTracks() || []) track.stop();
}

async function prepareMeter(context) {
  if (!context.audioWorklet) return false;
  const embedded = document.getElementById('offline-worklet');
  const url = embedded ? URL.createObjectURL(new Blob([embedded.textContent], {type:'text/javascript'})) : './meter.js';
  try { await context.audioWorklet.addModule(url); return true; }
  catch { return false; }
  finally { if (embedded) URL.revokeObjectURL(url); }
}

export async function microphone({studio, receive, onLoss, signal}) {
  if (!navigator.mediaDevices?.getUserMedia || !globalThis.AudioContext) {
    throw new Error('This browser can’t use a microphone here. Open an audio file instead.');
  }

  const context = new AudioContext({latencyHint: 'interactive'});
  const converter = new Downsampler(context.sampleRate, receive);
  let stream, node, resolveFlush, closing = false;
  function close() {
    closing = true;
    signal.removeEventListener('abort', close);
    release(stream);
    if (node) {
      node.disconnect();
      if (node.port) node.port.close();
      else node.onaudioprocess = null;
    }
    resolveFlush?.();
    if (context.state !== 'closed') context.close().catch(() => {});
  }
  signal.addEventListener('abort', close, {once:true});
  try {
    // Request permission and load the tiny local worklet together. Late permission
    // grants after cancellation are released without touching another recording.
    const resume = context.resume().then(() => true, () => false);
    const moduleReady = prepareMeter(context);
    stream = await navigator.mediaDevices.getUserMedia({
      video: false,
      audio: {
        channelCount: {ideal:1},
        noiseSuppression: {ideal:studio},
        echoCancellation: {ideal:studio},
        autoGainControl: {ideal:studio}
      }
    });
    signal.throwIfAborted();
    if (!await resume) throw new Error('The audio device didn’t start. Try again or open a file.');
    let source = context.createMediaStreamSource(stream);
    if (studio) {
      const highpass = context.createBiquadFilter();
      highpass.type = 'highpass';
      highpass.frequency.value = 75;
      highpass.Q.value = .707;
      const compressor = context.createDynamicsCompressor();
      compressor.threshold.value = -20;
      compressor.ratio.value = 2.2;
      compressor.knee.value = 12;
      compressor.attack.value = .005;
      compressor.release.value = .18;
      source = source.connect(highpass).connect(compressor);
    }
    if (await moduleReady) {
      signal.throwIfAborted();
      node = new AudioWorkletNode(context, 'pico-input', {channelCount:1, channelCountMode:'explicit'});
      node.port.onmessage = ({data}) => {
        if (data === 'done') resolveFlush?.();
        else if (!signal.aborted) converter.write(data);
      };
      node.onprocessorerror = () => { if (!closing) onLoss(); };
    } else {
      // Older embedded browsers without AudioWorklet still get local capture.
      signal.throwIfAborted();
      node = context.createScriptProcessor(1024, 1, 1);
      node.onaudioprocess = event => {
        if (!closing) converter.write(event.inputBuffer.getChannelData(0).slice());
      };
    }
    const track = stream.getAudioTracks()[0];
    if (track.readyState === 'ended') throw new Error('The mic disconnected. Select another mic and try again.');
    track.onended = () => { if (!closing) onLoss(); };
    context.onstatechange = () => {
      if (!closing && ['interrupted', 'suspended', 'closed'].includes(context.state)) onLoss();
    };
    source.connect(node);
    node.connect(context.destination); // the capture node always outputs silence
    return {
      suppressing: !!track.getSettings().noiseSuppression,
      async stop() {
        if (closing) return;
        closing = true;
        release(stream);
        try {
          if (node.port) {
            await new Promise(resolve => {
              const timeout = setTimeout(resolve, 450); // an interrupted audio thread might never acknowledge
              resolveFlush = () => { clearTimeout(timeout); resolve(); };
              node.port.postMessage('flush');
            });
          }
          if (!signal.aborted) converter.finish();
        } finally { close(); }
      }
    };
  } catch (error) {
    close();
    if (error.name === 'NotAllowedError') throw new Error('Mic access is blocked. Allow it in this tab’s site settings or open an audio file.');
    if (error.name === 'NotFoundError') throw new Error('No mic found. Connect a microphone or open an audio file.');
    if (error.name === 'NotReadableError') throw new Error('The mic is busy. Close other recording apps and try again.');
    throw error;
  }
}

async function probe(file, signal) {
  // Check reported duration before decoding compressed audio into memory.
  const url = URL.createObjectURL(file);
  const audio = new Audio();
  let timer, abort;
  try {
    return await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error('Couldn’t read this file. Try a WAV file.')), 8000);
      abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort, {once:true});
      audio.onloadedmetadata = () => resolve(audio.duration);
      audio.onerror = () => reject(new Error('This file couldn’t be opened. Try a WAV, MP3 or FLAC recording.'));
      audio.preload = 'metadata';
      audio.src = url;
    });
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', abort);
    audio.onloadedmetadata = audio.onerror = null;
    audio.removeAttribute('src');
    audio.load();
    URL.revokeObjectURL(url);
  }
}

export async function readFile(file, signal) {
  if (!file.size || file.size > maxFileSize) throw new Error('Choose a nonempty audio file up to 32 MB.');
  const duration = await probe(file, signal);
  if (duration > maxSeconds || !Number.isFinite(duration)) throw new Error('Choose a recording up to 10 minutes with a known duration.');
  signal.throwIfAborted();
  const decoder = new OfflineAudioContext(1, 1, rate);
  let decoded;
  try {
    decoded = await decoder.decodeAudioData(await file.arrayBuffer());
  } catch {
    throw new Error('Audio decoding failed. Try a WAV, MP3 or FLAC recording.');
  }
  signal.throwIfAborted();
  if (decoded.duration > maxSeconds) throw new Error('Choose a recording up to 10 minutes.');
  const pcm = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c);
    for (let i = 0; i < channel.length; i++) pcm[i] += channel[i] / decoded.numberOfChannels;
  }
  return pcm;
}

// 16-bit WAV preview and optional download. Use the same mono stream that feeds
// recognition, including mic processing and pauses. Only Save starts a download.
export function wavBlob(chunks, length) {
  const wav = new ArrayBuffer(44 + length * 2), view = new DataView(wav);
  const tag = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  tag(0, 'RIFF'); tag(8, 'WAVE'); tag(12, 'fmt '); tag(36, 'data');
  view.setUint32(4, length * 2 + 36, true);
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  view.setUint32(40, length * 2, true);
  let offset = 44;
  for (const samples of chunks) {
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const x = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, Math.round(x * 32767), true);
    }
  }
  return new Blob([wav], {type:'audio/wav'});
}
