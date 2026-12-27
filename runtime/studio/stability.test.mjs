import test from 'node:test';
import assert from 'node:assert/strict';
import {LivePreview,rate,tokens} from './speech.js';
import {passages} from './passages.js';

function settled(text) {
  const preview = new LivePreview();
  let seconds = 4;
  const send = hypothesis => preview.update(hypothesis, Math.round((seconds += .6) * rate));
  assert.equal(send(text),text);
  assert.equal(send(text),text);
  return send;
}
test('Insertions, deletions and disputed names keep the live tail and need matching evidence', () => {
  const start = 'We packed lunch beside the lake';
  for (const revised of ['We packed a late lunch beside the lake',
                          'We packed beside the lake',
                          'We packed snacks beside the lake',
                          'Then we packed lunch beside the lake']) {
    const send = settled(start);
    assert.equal(send(revised+' and'),start+' and');
    assert.equal(send(revised+' and came home.'),revised+' and came home.');
  }
  const send = settled(start);
  assert.equal(send('She packed lunch beside the lake at'),start+' at');
  assert.equal(send('I packed lunch beside the lake at noon'),start+' at noon');
  assert.equal(send('She packed lunch beside the lake at noon sharp.'),'She packed lunch beside the lake at noon sharp.');
});
test('One stray word can neither unlock a stable prefix nor ratify an unrelated change', () => {
  const first = 'The train stopped at the small station';
  const send = settled(first);
  assert.equal(send('This bus stopped at the small station when'),first+' when');
  assert.equal(send('This shuttle stopped at the small station when the'),first+' when the');
  assert.equal(send(first+' when the lights'),first+' when the lights');
  assert.equal(send('This bus stopped at the small station when the lights went'),first+' when the lights went');
  assert.equal(send('This bus stopped at the small station when the lights went out.'),
               'This bus stopped at the small station when the lights went out.');
});
test('Two separate changes stay tentative while a speaker repeats an entire phrase', () => {
  const before = 'We plan a day trip with the green bus this weekend';
  const after = 'They plan a day trip with the red bus this weekend';
  const send = settled(before);
  assert.equal(send(after+' this weekend'),before+' this weekend');
  assert.equal(send(after+' this weekend for sure.'),after+' this weekend for sure.');
  assert.equal(send(after+' this weekend for sure, for sure.'),after+' this weekend for sure, for sure.');
});
test('Word-break changes converge and repeated genuine corrections still work', () => {
  const before = 'Deliver the notebook to my office';
  const after = 'Deliver the note book to my office';
  const send = settled(before);
  assert.equal(send(after+' at'),before+' at');
  assert.equal(send(after+' at five'),after+' at five');
  assert.equal(send(before+' at five in'),after+' at five in');
  assert.equal(send(before+' at five in the'),after+' at five in the');
  assert.equal(send(before+' at five in the morning'),before+' at five in the morning');
  const changed = 'Deliver the package to my office at five in the morning';
  assert.equal(send(changed+' if'),before+' at five in the morning if');
  assert.equal(send(changed+' if possible.'),changed+' if possible.');
});
test('Genuine restarts and a second shorter decoding are not locked out', () => {
  const before = 'I marked another place near the park';
  const send = settled(before);
  assert.equal(send('I marked'),before);
  assert.equal(send('I marked'),'I marked');
  assert.equal(send('I marked a new spot.'),'I marked a new spot.');
  const restart = settled(before);
  assert.equal(restart('Send a note to the committee.'),before);
  assert.equal(restart('Sorry, we should reschedule.'),before);
  assert.equal(restart('Actually another day would work.'),'Actually another day would work.');
});
test('A rejected loop cannot supply votes or get spliced into the displayed tail', () => {
  const before = 'The children were playing in the garden';
  const other = 'Our children were playing in the garden';
  const send = settled(before);
  assert.equal(send(other+' and'),before+' and');
  assert.equal(send(other+' and walk'.repeat(60)),before+' and');
  assert.equal(send('My children were playing in the garden and laughing'),before+' and laughing');
  assert.equal(send(other+' and laughing loudly.'),other+' and laughing loudly.');
});
test('Two legal hypotheses cannot be joined into an over-budget preview', () => {
  const preview = new LivePreview();
  const first = 'A blue coat and hat fit in my packed bag';
  const next = 'packed bag so I can go to the next stop by bus on the very last day of our trip out west';
  assert.equal(preview.update(first,rate),first);
  assert.equal(preview.update(first,1.6*rate),first);
  // 22 valid words plus 8 carried over would exceed the ceiling at 2.2 s.
  assert.equal(preview.update(next,2.2*rate),first);
  assert.equal(preview.update(next,2.8*rate),next);
});
test('Established repeats resist brief smoothing and still allow an actual deletion', () => {
  for (const repeated of ['yes','please stop','I was going','before we left home']) {
    const before = 'They said '+repeated+', '+repeated+' while we waited';
    const after = 'They said '+repeated+' while we waited';
    const back = settled(before);
    assert.equal(back(after+' in'),before+' in');
    assert.equal(back(after+' in the'),before+' in the');
    assert.equal(back(before+' in the rain.'),before+' in the rain.');
    const corrected = settled(before);
    assert.equal(corrected(after+' in'),before+' in');
    assert.equal(corrected(after+' in the'),before+' in the');
    assert.equal(corrected(after+' in the rain.'),after+' in the rain.');
  }
});
test('A settled substitution can be reversed without flickering or delaying the live tail', () => {
  const suffix = ' read the last page of the book in the garden beside the old house';
  const before = 'She' + suffix;
  const after = 'We' + suffix;
  const send = settled(before);
  assert.equal(send(after + ' as'), before + ' as');
  assert.equal(send(after + ' as the'), after + ' as the');
  assert.equal(send(before + ' as the sun'), after + ' as the sun');
  assert.equal(send(before + ' as the sun came'), after + ' as the sun came');
  assert.equal(send(before + ' as the sun came up'), before + ' as the sun came up');
});
test('The 843 existing clean progressions still render immediately', () => {
  let count = 0;
  for (const {text} of passages) {
    const words = tokens(text);
    const preview = new LivePreview();
    for (let index = 0; index < words.length; index += 3) {
      const partial = text.slice(0,words[Math.min(index + 2,words.length - 1)].end);
      assert.equal(preview.update(partial,rate + index * rate / 5),partial);
      ++count;
    }
  }
  assert.equal(count,843);
});
test('Shifted anchor stress across all passages, preserving duplicate words and the next update', () => {
  let count = 0;
  for (const {text} of passages) {
    const words = tokens(text).map(w=>w.word);
    for (let n = 6; n <= Math.min(24, words.length-4); n+=2) {
      const pos = Math.floor(n/3);
      const before = words.slice(0,n);
      const middle = words.slice(n,n+2);
      const tail = words.slice(n+2,n+4);
      const variants = [
        [...before.slice(0,pos), ...before.slice(pos+1)],
        [...before.slice(0,pos), before[pos], ...before.slice(pos)],
        [...before.slice(0,pos), before[pos]+before[pos+1], ...before.slice(pos+2)]
      ];
      for (const edited of variants) {
        const send = settled(before.join(' '));
        assert.equal(send([...edited,...middle].join(' ')),[...before,...middle].join(' '));
        assert.equal(send([...edited,...middle,...tail].join(' ')),[...edited,...middle,...tail].join(' '));
        ++count;
      }
    }
  }
  assert.equal(count,1002);
});
