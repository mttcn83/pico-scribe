// Development checks. Run "node --test outputs/studio/studio.test.mjs" from the workspace.
import test from 'node:test';
import assert from 'node:assert/strict';
import {align, tokens, stitch, LivePreview, Segmenter, rate} from './speech.js';
import {Downsampler, wavBlob} from './capture.js';
import {passages} from './passages.js';

const speech = seconds => Float32Array.from({length:Math.round(seconds * rate)}, (_, i) => {
  const t = i / rate;
  // Voiced harmonics with changing amplitude and pitch. Exercises the detector,
  // never used as evidence for real speech accuracy.
  const phase = Math.PI * 2 * (193 * t + Math.sin(27 * t) * .25);
  return (.06 + .04 * Math.sin(17 * t)) * (Math.sin(phase) + .24 * Math.sin(phase * 3));
});
const silence = seconds => new Float32Array(Math.round(rate * seconds));
const join = chunks => {
  const out = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.length; }
  return out;
};
const scan = (pcm, live = true, capacity) => {
  const events = [];
  const vad = new Segmenter(item => events.push(item), live, capacity);
  for (let i = 0; i < pcm.length; i += 623) vad.push(pcm.subarray(i, i + 623));
  vad.finish();
  vad.finish();
  return events;
};

test('All original passages fit the scoring window and contain unique titles', () => {
  assert.equal(passages.length, 42);
  assert.equal(new Set(passages.map(p => p.title)).size, passages.length);
  for (const {text} of passages) {
    const words = tokens(text);
    assert.ok(words.length >= 10 && words.length < 1000);
    assert.equal(align(words, words).wer, 0);
  }
});

test('Word distance is case and punctuation insensitive, keeps all three edit types', () => {
  const ref = tokens("Where’s my bag of green apples?");
  const same = tokens("where's my bag of green apples.");
  assert.equal(align(ref, same).wer, 0);
  const x = align(ref, tokens("oh where's my box of apples"));
  assert.equal(x.changed, 1);
  assert.equal(x.extra, 1);
  assert.equal(x.missed, 1);
  assert.equal(x.wer, .5);
  assert.equal(align(tokens('one'), tokens('one two three four')).wer, 3);
  assert.equal(align(ref, []).wer, 1);
  assert.equal(align([], same).wer, null);
  assert.throws(() => align(ref, Array(10001)), RangeError);
});
test('Preview alignment ignores unread suffix and does not advance without matches', () => {
  const ref = tokens('Here we are again');
  assert.equal(align(ref, tokens('Here we'), true).next, 2);
  assert.equal(align(ref, tokens('Other sentence'), true).next, 0);
});
test('A single runaway preview never reaches the display or poisons the next update', () => {
  const preview = new LivePreview();
  assert.equal(new LivePreview().update('read rtead read '.repeat(14), 12 * rate), '');
  assert.equal(preview.update('read'.repeat(120), rate), '');
  const good = 'I like to read';
  assert.equal(preview.update(good, 1.6 * rate), good);
  assert.equal(preview.update(good + ' read'.repeat(150), 2.2 * rate), good);
  assert.equal(preview.update('', 2.8 * rate), good);
  const next = good + ' a book under the tree.';
  assert.equal(preview.update(next, 3.4 * rate), next);
});
test('Detect typo and phrase bursts even when the total word rate is plausible', () => {
  const good = 'A week ago we went to the beach to read.';
  const bursts = [
    'Read read read rtead read READ, read read.',
    'Read read raed read reads read red read.',
    'Read reed read. Raid read raid rtead read really read reed raid read read. Read really.',
    'To the beach! To the beech, to the beach, to the beach.',
    'Over here, over here, over here, over here.'
  ];
  for (const burst of bursts) {
    const preview = new LivePreview();
    assert.equal(preview.update(good, 7 * rate), good);
    for (const seconds of [7.6,8.2,8.8]) {
      assert.equal(preview.update(good + ' ' + burst, seconds * rate), good);
    }
    assert.equal(preview.update(good + ' Then we swam.', 9.4 * rate), good + ' Then we swam.');
  }
});
test('Keep spoken repetitions that build over time, including skipped CPU previews', () => {
  const rhyme = 'seat meat neat heat heal heel feel feet meet';
  assert.equal(new LivePreview().update(rhyme, 2 * rate), rhyme);
  for (const pattern of ['Go! ', 'Tick tock. ', 'Here I am! ']) {
    const preview = new LivePreview();
    for (let n = 1; n <= 12; n++) {
      const expected = pattern.repeat(n).trim();
      assert.equal(preview.update(expected, (1 + .6 * n) * rate), expected);
    }
    const later = pattern.repeat(17).trim();
    assert.equal(preview.update(later, 13 * rate), later);
  }
});
test('Clean text arrives immediately at every normal reading update', () => {
  for (const {text} of passages) {
    const words = tokens(text);
    const preview = new LivePreview();
    for (let index = 0; index < words.length; index += 3) {
      const partial = text.slice(0, words[Math.min(index + 2, words.length - 1)].end);
      assert.equal(preview.update(partial, rate + index * rate / 5), partial);
    }
  }
});
test('Stable words resist a transient rewrite while new speech and corrections appear', () => {
  const preview = new LivePreview();
  const first = 'I like to read';
  const next = first + ' by the';
  assert.equal(preview.update(first, rate), first);
  assert.equal(preview.update(next, 1.6 * rate), next);
  assert.equal(preview.update('I love to read by the sea.', 2.2 * rate), next + ' sea.');
  const corrected = 'I love to read by the sea at night.';
  assert.equal(preview.update(corrected, 2.8 * rate), corrected);
  assert.equal(preview.update('I love to read by the sea at noon.', 3.4 * rate), corrected.replace('night', 'noon'));
  const revised = 'Actually I meant the morning.';
  assert.equal(preview.update(revised, 4 * rate), corrected.replace('night', 'noon'));
  assert.equal(preview.update(revised, 4.6 * rate), revised);
  assert.equal(new LivePreview().update('A new phrase.', rate), 'A new phrase.');
});
test('Repeated words are deduplicated only at deliberately overlapped seams', () => {
  assert.equal(stitch('I said go.', 'Go now.', false), 'I said go. Go now.');
  assert.equal(stitch('A few green apples', 'Green apples were left.', true), 'A few green apples were left.');
});
test('Silence, single ticks, fixed low hum and synthetic white hiss stay local', () => {
  let seed = 5;
  const x = silence(8);
  assert.equal(scan(x).length, 0);
  x[313] = .75;
  assert.equal(scan(x).length, 0);
  assert.equal(scan(x.map((_, i) => .04 * Math.sin(2 * Math.PI * 60 * i / rate))).length, 0);
  assert.equal(scan(x.map(() => {
    seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
    return .025 * (seed / 2 ** 31 - 1);
  })).length, 0);
});
test('Detection keeps soft and hard attacks, quiet tails and sub-frame endings', () => {
  for (const gain of [1,.01]) {
    const voice = speech(3.219).map(x => x * gain);
    const input = join([silence(4.111), voice, silence(1.731)]);
    const events = scan(input);
    const finals = events.filter(x => x.final);
    assert.equal(finals.length, 1);
    const data = finals[0].audio;
    assert.ok(data.length > voice.length);
    const start = data.indexOf(voice[1]) - 1;
    assert.ok(start >= .5 * rate && start <= 1.4 * rate);
    assert.deepEqual(data.subarray(start, start + voice.length), voice);
    assert.deepEqual(scan(voice, false).at(-1).audio, voice);
  }
});
test('Quick pauses preserve a single phrase. Long pauses commit two separate phrases.', () => {
  const first = speech(2.1), second = speech(1.1);
  const input = pause => join([first, silence(pause), second]);
  assert.equal(scan(input(.42), false).length, 1);
  assert.equal(scan(input(3.5), false).length, 2);
  const partials = scan(first).filter(e => !e.final);
  assert.deepEqual(partials.map(e => e.audio.length), [rate, 1.6 * rate]);
});
test('A faint voice can dip below onset level without losing the middle or repetitions', () => {
  const first = speech(.9).map(x => .008 * x);
  const middle = speech(2.2).map(x => .001 * x);
  const clip = join([first, middle, first]);
  const packets = scan(clip);
  assert.equal(packets[0].audio.length, rate);
  const finals = packets.filter(x => x.final);
  assert.equal(finals.length, 1);
  assert.deepEqual(finals[0].audio, clip);
  assert.equal(scan(middle).length, 0);
});
test('A steady faint tone cannot hold a soft phrase open', () => {
  const voice = speech(.94).map(x => .008 * x);
  const tone = silence(5).map((_, i) => .0001 * Math.sin(2 * Math.PI * 220 * i / rate));
  assert.equal(scan(tone).length, 0);
  const finals = scan(join([voice, tone])).filter(x => x.final);
  assert.equal(finals.length, 1);
  assert.ok(finals[0].audio.length < voice.length + rate);
});
test('Continuous speech is bounded, overlapped and recoverable for both engines', () => {
  const input = speech(48.1);
  for (const limit of [23 * rate, 15 * rate]) {
    const events = scan(input, false, limit);
    assert.ok(events.length > 1);
    assert.ok(events.every(x => x.audio.length <= limit));
    assert.ok(events.slice(1).every(x => x.overlap));
    const restored = join(events.map(({audio}, i) => i ? audio.subarray(.72 * rate) : audio));
    assert.equal(restored.length, input.length);
    assert.deepEqual(restored, input);
  }
});
test('Resampling across 44.1/48 kHz message boundaries preserves sample count and rejects aliasing', () => {
  for (const hz of [44100, 48000]) {
    for (const f of [1000, 11000]) {
      const chunks = [];
      const src = new Downsampler(hz, x => chunks.push(x));
      const x = Float32Array.from({length:hz}, (_, i) => .75 * Math.sin(2 * Math.PI * i * f / hz));
      for (let i = 0; i < x.length; i += 317) src.write(x.subarray(i, i + 317));
      src.finish();
      const y = join(chunks);
      assert.ok(Math.abs(y.length - rate) <= 1);
      const rms = Math.sqrt(y.reduce((acc, a) => acc + a ** 2, 0) / y.length);
      if (f > 8000) assert.ok(rms < .01);
      else assert.ok(rms > .5 && rms < .56);
    }
  }
});
test('WAV replay has a valid header and intact first and last samples', async () => {
  const content = await wavBlob([new Float32Array([.25,-.25]),new Float32Array([1])],3).arrayBuffer();
  const view = new DataView(content);
  assert.equal(view.byteLength, 50);
  assert.equal(view.getUint32(24,true), rate);
  assert.equal(view.getUint32(40,true), 6);
  assert.equal(view.getInt16(44,true), 8192);
  assert.equal(view.getInt16(48,true), 32767);
});

import {finishText} from './speech.js';
test('closing a recording keeps all words, internal commas and existing punctuation', () => {
  assert.equal(finishText('Wait, wait, that was Thursday,'), 'Wait, wait, that was Thursday.');
  assert.equal(finishText('Meet me at 4,'), 'Meet me at 4.');
  for (const s of ['', 'Oh,', 'No, really?', 'What if…', 'Yes, yes!', 'I was']) {
    assert.equal(finishText(s), s);
  }
});
