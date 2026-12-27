import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import assert from 'node:assert/strict';
import test from 'node:test';

const source = readFileSync(new URL('../portable/source/worker.js', import.meta.url), 'utf8');

function exercise(transfer, valid) {
  const size = (valid ? 16 : 17) * 16000;
  const frames = Array.from({length: 4}, (_, i) => new Float32Array(size - i).fill(i + 1));
  const buffers = frames.map(x => x.buffer);
  if (!transfer) for (const buffer of buffers) buffer.transfer = undefined;
  const memory = {buffer: new ArrayBuffer(16 + size * 4)};
  let calls = 0;
  const instance = {
    memory, wave: () => 16,
    prepare(slot, length) {
      assert.equal(frames[slot], null);
      assert.equal(length, size - slot);
      assert.equal(buffers[slot].byteLength, transfer ? 0 : 4 * length);
      const pcm = new Float32Array(memory.buffer, 16, length);
      assert.ok(pcm.every(sample => sample === slot + 1));
      calls++;
      return length <= 16 * 16000;
    },
  };
  const prepare = runInNewContext(source + '\nengine = instance; prepareFrame;', {instance});
  if (valid) {
    for (let slot = 0; slot < 4; slot++) prepare(frames, slot);
    assert.equal(calls, 4);
  } else {
    assert.throws(() => prepare(frames, 0), /Unsupported audio length/);
    assert.equal(calls, 1);
  }
}

test('worker releases four transferred audio buffers without losing samples', () => exercise(true, true));
test('worker supports older browsers without buffer transfer', () => exercise(false, true));
test('worker still rejects an unsupported recording', () => exercise(true, false));
