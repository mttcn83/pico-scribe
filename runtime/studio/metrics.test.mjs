import test from 'node:test';
import assert from 'node:assert/strict';
import {InferenceMeter, formatSpeed, formatMemory} from './metrics.js';
import {Segmenter, rate} from './speech.js';

function clip(start, seconds) {
  return {start: start * rate, audio: new Float32Array(rate * seconds)};
}

test('Repeated previews cost time but never multiply audio duration', () => {
  const meter = new InferenceMeter();
  assert.equal(meter.speed, null);
  meter.complete(meter.start([clip(0, 1)], 0), 250);
  assert.equal(meter.speed, 4);
  meter.complete(meter.start([clip(0, 2)], 1000), 1250);
  assert.equal(meter.speed, 4);
  // A final pass can trim silence or move the split back into the preview.
  meter.complete(meter.start([clip(0, 1.5)], 3500), 4000);
  assert.equal(meter.speed, 2);
  assert.equal(meter.samples, 2 * rate);
  meter.complete(meter.start([clip(1, 3)], 5000), 6000);
  assert.equal(meter.speed, 2);
  assert.equal(meter.samples, 4 * rate);
});

test('File batches keep durations after transfer and exclude gaps, idle time and canceled work', () => {
  const meter = new InferenceMeter();
  const batch = [clip(2, 1), clip(5, 2), clip(8, 3), clip(12, 4)];
  const request = meter.start(batch, 10);
  for (const item of batch) {
    structuredClone(item.audio, {transfer: [item.audio.buffer]});
    assert.equal(item.audio.length, 0);
  }
  meter.complete(request, 2010);
  assert.equal(meter.speed, 5);
  meter.start([clip(20, 5)], 6000); // Dropped request never completes.
  assert.equal(meter.speed, 5);
  meter.complete(meter.start([clip(20, 1)], 12000), 12200);
  assert.equal(meter.samples, 11 * rate);
  assert.equal(meter.speed, 5);
  assert.equal(new InferenceMeter().speed, null);
});

test('Real segmenter timing with live previews and forced seams counts every source sample once', () => {
  const meter = new InferenceMeter();
  let count = 0, previews = 0, seams = 0;
  const vad = new Segmenter(segment => {
    segment.start = vad.total - vad.used;
    if (segment.overlap) seams++;
    if (!segment.final) previews++;
    meter.complete(meter.start([segment], count * 250), count * 250 + 100);
    count++;
  }, true, 15 * rate);
  // Always-voiced detector isolates segmentation from the acoustic classifier.
  vad.detector.inspect = () => ({speech:true, db:-20});
  const audio = new Float32Array(42 * rate + 147);
  vad.push(audio);
  vad.finish();
  assert.ok(previews > 0 && seams > 0);
  assert.equal(meter.samples, audio.length);
  assert.equal(meter.ms, count * 100);
});

test('Missing measurements cannot look like zero usage or infinite speed', () => {
  for (const invalid of [undefined, null, 0, -1, NaN, Infinity]) {
    assert.equal(formatSpeed(invalid), '—');
    assert.equal(formatMemory(invalid), '—');
  }
  const meter = new InferenceMeter();
  meter.complete(meter.start([clip(0, 1)], 2), 2);
  assert.equal(meter.speed, null);
  assert.equal(formatSpeed(.0005), '<0.01×');
  assert.equal(formatSpeed(2.537), '2.54×');
  assert.equal(formatMemory(134217728), '134 MB');
  assert.equal(formatMemory(1048576), '1.0 MB');
});

test('Worker memory changes on allocation, buffer growth and release, ignoring late events', async t => {
  const readings = [];
  let worker;
  globalThis.document = {getElementById: () => null};
  globalThis.Worker = class {
    constructor() { worker = this; }
    postMessage({port}) { port.close(); }
    terminate() { this.closed = true; }
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.document;
  });
  const {portableTranscribe, releaseWorker, onWorkerMemory} = await import('./portable.js');
  t.after(releaseWorker);
  onWorkerMemory((...values) => readings.push(values));
  const control = new AbortController();
  const inFlight = portableTranscribe([clip(0, 1).audio], control.signal);
  const post = worker.onmessage;
  post({data:{wasmBytes:130000000, readBytes:0}});
  post({data:{wasmBytes:130000000, readBytes:0}});
  post({data:{wasmBytes:130000000, readBytes:1048576}});
  control.abort();
  await assert.rejects(inFlight, /canceled/);
  assert.equal(worker.closed, true);
  assert.deepEqual(readings, [[130000000, 0], [130000000, 1048576], [null, null]]);
  const retry = portableTranscribe([clip(0, 1).audio], new AbortController().signal);
  post({data:{wasmBytes:42, done:true}});
  assert.equal(readings.length, 3);
  worker.onmessage({data:{wasmBytes:130000000, readBytes:5000000, done:true, text:'speech'}});
  assert.equal((await retry).text, 'speech');
  assert.deepEqual(readings.at(-1), [130000000, 5000000]);
  releaseWorker();
  assert.deepEqual(readings.at(-1), [null, null]);
});
