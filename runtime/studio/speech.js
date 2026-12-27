// Browser-only helpers. Neither the VAD nor the request queue can see the reading passage.
export const rate = 16000;
const hop = rate / 50; // 20 ms
const preRoll = 32 * hop;
const maxSegment = 23 * rate;

// Cheap voice features, deliberately separate from any mic enhancement. This detector
// chooses when to request a transcript. It never mutes samples in the recorded take.
export class VoiceDetector {
  constructor() {
    this.noise = -68;
    this.baseline = null;
    this.rumble = 0;
    this.window = new Float32Array(hop / 4);
    this.recent = 0;
    this.frames = 0;
    this.active = false;
    this.peakDb = -Infinity;
  }

  inspect(buffer, offset) {
    let previous = 0, crossings = 0, energy = 0, delta = 0, lowEnergy = 0;
    const w = this.window;
    for (let i = 0; i < w.length; ++i) {
      let sum = 0;
      for (let j = 0; j < 4; j++) {
        const x = buffer[offset + 4 * i + j];
        this.rumble += .045 * (x - this.rumble);
        const y = x - this.rumble;
        crossings += (y * previous < 0);
        energy += y * y;
        delta += (y - previous) ** 2;
        previous = y;
        sum += y;
      }
      w[i] = sum * .25;
      lowEnergy += w[i] ** 2;
    }

    const db = 10 * Math.log10(energy / hop + 1e-12);
    // A quiet mic can put most syllables below the normal onset threshold.
    // Only after a voiced onset, allow 24 dB more range for an entirely soft
    // phrase. Keep the same SNR, pitch and pause checks. Never boost the PCM.
    this.peakDb = this.active ? Math.max(this.peakDb, db) : db;
    const floorDb = this.active && this.peakDb < -56 ? -106 : -82;
    this.noise = Math.max(floorDb, this.noise);
    const low = 4 * lowEnergy / (energy + 1e-12);
    const high = delta / (energy + 1e-12);
    const band = crossings >= 4 && crossings < 115 && low > .43 && high > .004;
    // Pitch strength after 4x box decimation. Ignore DC, steady high hiss and
    // clicks. Sum-normalized autocorrelation penalizes isolated transients.
    let harmonicity = 0;
    if (band && db > floorDb + 3) {
      for (let lag = 10; lag <= 47; ++lag) {
        let dot = 0, power = 0;
        for (let i = lag; i < w.length; ++i) {
          const a = w[i], b = w[i - lag];
          dot += a * b;
          power += a * a + b * b;
        }
        harmonicity = Math.max(harmonicity, 2 * dot / (power + 1e-12));
      }
    }
    if (this.baseline === null) this.baseline = db;
    const change = Math.abs(db - this.baseline);
    const snr = db - this.noise;
    // A faint stationary tone after speech can otherwise extend a phrase
    // indefinitely. Ignore its pitch cue once the level has settled.
    if (db < -79 && harmonicity > .985 && change < 1.2) harmonicity = 0;
    const soft = harmonicity > .54 && snr > 2;
    const start = band && db > floorDb + 5 && (soft || (snr > 6 && harmonicity > .28));
    // A steady tone can look more periodic than a person. Require variation at
    // onset, then lower the bar to retain unvoiced phones and quiet word ends.
    const candidate = start && (change > 1.8 || this.active || this.recent !== 0);
    this.recent = ((this.recent << 1) | Number(candidate)) & 31;
    const onset = (this.recent & (this.recent - 1)) !== 0;
    if (onset) this.active = true;
    const speech = onset || (this.active && snr > 7 && db > floorDb + 8 &&
      ((band && harmonicity > .21) || (low > .33 && high > .025 && change > 2)));

    // Track the noise floor quickly after sudden silence, slowly upward through
    // non-speech and very slowly during likely speech. Never learn speech as noise.
    const floor = Math.max(floorDb, db);
    const speed = floor < this.noise ? .25 : speech || start ? .001 : .055;
    this.noise += (floor - this.noise) * speed;
    this.baseline += (db - this.baseline) * .18;
    this.frames++;
    return {speech, db};
  }

  resetPhrase() {
    this.active = false;
    this.recent = 0;
  }
}

export class Segmenter {
  constructor(emit, live = true, capacity = maxSegment) {
    this.capacity = capacity;
    this.emit = emit;
    this.live = live;
    this.detector = new VoiceDetector();
    this.buffer = new Float32Array(capacity);
    this.levels = new Float32Array(capacity / hop);
    this.used = 0;
    this.lastSpeech = 0;
    this.total = 0;
    this.nextPartial = rate;
    this.overlap = false;
    this.closed = false;
  }

  get speaking() {
    return this.lastSpeech > 0 && this.used - this.lastSpeech < .36 * rate;
  }

  push(pcm) {
    if (this.closed) throw new Error('This take has ended.');
    for (let i = 0; i < pcm.length;) {
      const n = Math.min(pcm.length - i, hop - this.used % hop);
      this.buffer.set(pcm.subarray(i, i + n), this.used);
      this.used += n;
      this.total += n;
      i += n;
      if (this.used % hop === 0) this.analyze();
    }
  }

  analyze() {
    const {speech, db} = this.detector.inspect(this.buffer, this.used - hop);
    this.levels[this.used / hop - 1] = db;
    if (speech) this.lastSpeech = this.used;
    if (!this.lastSpeech) {
      // Retain enough lead-in for breathy openings and the detector's lookahead.
      if (this.used >= preRoll * 2) this.discard(preRoll);
      return;
    }
    const quiet = this.used - this.lastSpeech;
    const endPause = this.used >= this.capacity - 6 * rate ? .36 : this.used >= 10 * rate ? .55 : 1.35;
    if (quiet >= endPause * rate) {
      const end = this.lastSpeech + Math.min(quiet / 2, .46 * rate);
      this.request(Math.floor(end / hop) * hop, true);
      this.discard(Math.floor(end / hop) * hop);
      this.lastSpeech = 0;
      this.overlap = false;
      this.detector.resetPhrase();
    } else if (this.used >= this.capacity) {
      // Continuous speech gets a seam around a low-energy 100 ms interval and
      // some shared context on both sides. Never split a normal pause this way.
      let cut = 0, best = Infinity;
      for (let i = (this.capacity - 6 * rate) / hop; i < (this.capacity - rate) / hop; i++) {
        let level = 0;
        for (let j = -2; j <= 2; j++) level += this.levels[i + j];
        if (level <= best) { best = level; cut = i * hop; }
      }
      this.request(cut + .36 * rate, true);
      this.discard(cut - .36 * rate);
      this.overlap = true;
    } else if (this.live && this.used >= this.nextPartial && quiet < .58 * rate) {
      this.request(this.used, false);
      this.nextPartial = this.used + .6 * rate;
    }
  }

  discard(samples) {
    this.buffer.copyWithin(0, samples, this.used);
    this.levels.copyWithin(0, samples / hop, this.used / hop);
    this.used -= samples;
    this.lastSpeech = Math.max(0, this.lastSpeech - samples);
    this.nextPartial = rate;
  }

  request(end, final) {
    this.emit({ audio: this.buffer.slice(0, end), final, overlap: this.overlap });
  }

  finish() {
    if (this.closed) return;
    this.closed = true;
    if (this.lastSpeech) this.request(this.used, true);
    this.buffer = null;
    this.levels = null;
  }
}

const tokenPattern = /[\p{L}\p{N}]+(?:[’'][\p{L}\p{N}]+)*/gu;
export function tokens(text) {
  return Array.from(text.matchAll(tokenPattern), match => ({
    value: match[0].normalize('NFC').toLowerCase().replaceAll(/[’']/g, ''),
    word: match[0], start: match.index, end: match.index + match[0].length
  }));
}

// A looping decoder occasionally inserts, drops, swaps or changes a letter.
// Fuzzy matches count only toward loop detection, never stitching or scoring.
function resembles(a, b) {
  if (a === b) return true;
  if (a.length < b.length) [a, b] = [b, a];
  if (a.length < 4 || a.length - b.length > 1) return false;
  let i = 0;
  while (i < b.length && a[i] === b[i]) ++i;
  if (a.length !== b.length) return a.slice(i + 1) === b.slice(i);
  return a.slice(i + 1) === b.slice(i + 1) ||
    (a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2));
}

function echoRun(words, period) {
  let best = 0, run = 0, exact = -1;
  for (let i = period; i < words.length; ++i) {
    const a = words[i].value, b = words[i - period].value;
    if (a === b) exact = i;
    run = resembles(a, b) ? run + 1 : Math.max(0, run - 2);
    // Similar-sounding sequences alone can be genuine word lists.
    if (exact > i - run) best = Math.max(best, run);
  }
  return best;
}

function newLoop(words, previous, elapsed) {
  // Allow repetitions that grow at speaking pace, even on a slow device that
  // skips some requests. Only quarantine sudden bursts of the same pattern.
  const growth = words.length - previous.length;
  if (growth > 9 * elapsed + 4) {
    // Interleaved variants can break every short cycle. Require both an
    // implausible jump in length and mostly recycled words in its new tail.
    const distinct = new Set(words.slice(previous.length).map(w => w.value));
    if (distinct.size * 2 <= growth) return true;
  }
  for (let period = 1; period <= 8 && 3 * period <= words.length; ++period) {
    const run = echoRun(words, period);
    // Count new echoes beyond the first occurrence. Cap the allowance for a
    // delayed first response so one long loop can never fill the transcript.
    const burst = Math.min(16, Math.max(5, Math.ceil(7 * elapsed) - period));
    if (run >= 2 * period && run >= burst + echoRun(previous, period)) return true;
  }
  return false;
}

// Check both decoder output and any proposed splice. A shifted join can
// produce a longer string than either input, even when both inputs were safe.
function previewWords(text, seconds, previous, elapsed) {
  if (text.length > 64 * seconds + 32) return null;
  const words = tokens(text);
  if (!words.length || words.length > 9 * seconds + 3 || newLoop(words, previous, elapsed)) return null;
  return words;
}

function sameWords(a, b) {
  let n = 0;
  while (n < a.length && a[n].value === b[n]?.value) ++n;
  return n;
}

// Join at two or more common words even when an insertion, deletion or split
// moved them. Prefer a run reaching the confirmed boundary, then the longest
// run and the smallest shift. Only a disputed prefix needs this scratch row.
function sharedRun(before, after, from, confirmed) {
  const runs = new Uint16Array(after.length + 1);
  let best = 0, anchor = null;
  for (let i = before.length - 1; i >= from; --i) {
    for (let j = from; j < after.length; ++j) {
      runs[j] = before[i].value === after[j].value ? runs[j + 1] + 1 : 0;
      if (runs[j] < 2) continue;
      const score = runs[j] + (i + runs[j] >= confirmed ? before.length : 0);
      if (score > best || (score === best && Math.abs(i - j) < Math.abs(anchor.i - anchor.j))) {
        best = score;
        anchor = {i, j, last: runs[j] - 1};
      }
    }
  }
  return anchor;
}

// The recognizer can smooth over a real spoken repetition. Check for the
// exact adjacent phrase, including a single repeated word.
function dropsRepeat(words, from, anchor) {
  const count = anchor.i - from;
  if (anchor.j !== from || count > from) return false;
  for (let i = from; i < anchor.i; ++i) {
    if (words[i - count].value !== words[i].value) return false;
  }
  return true;
}

// One instance per in-progress phrase. No passage, previous phrase or final
// recognition result enters this filter. The sample count is cumulative.
export class LivePreview {
  text = '';
  words = [];
  proposals = [];
  respaced = -1;
  replaced = new Map();
  held = 0;
  confirmed = 0;
  samples = 0;

  update(text, samples) {
    const elapsed = (samples - this.samples) / rate;
    this.samples = samples;
    const seconds = samples / rate;
    let words = previewWords(text, seconds, this.words, elapsed);
    if (!words) return this.text;

    let same = sameWords(words, this.words);
    let pending = false;
    if (same < this.confirmed) {
      // A different guess is not confirmation. Count only recent proposals
      // with this exact prefix, including the first word of the joining run.
      const anchor = sharedRun(this.words, words, same, this.confirmed);
      const need = anchor ? anchor.j + 1 : Math.min(words.length, same + 2);
      let votes = 0, agreed = 0;
      for (const prior of this.proposals) {
        if (same === words.length && prior.length !== same) continue;
        const count = sameWords(words, prior);
        if (count >= need) { ++votes; agreed = Math.max(agreed, count); }
      }
      // Require an extra vote to undo a settled word break with identical
      // letters, or to remove an established, adjacent spoken repetition.
      const letters = (list, end) => list.slice(same, end).map(w => w.value).join('');
      const spacing = anchor && anchor.i !== anchor.j &&
        letters(this.words, anchor.i) === letters(words, anchor.j);
      const repeat = anchor && anchor.i <= this.confirmed && dropsRepeat(this.words, same, anchor);
      // A settled substitution that flips back and forth can redraw a whole
      // line. Require one more vote on a reversal, but keep appending the tail.
      const aligned = anchor && anchor.i === anchor.j;
      const reversal = aligned && this.replaced.get(same) === words[same].value;
      const cautious = repeat || reversal || (spacing && this.respaced === same);
      if (votes >= (cautious ? 2 : 1)) {
        if (aligned) {
          for (let i = same; i < anchor.i; ++i) {
            if (this.words[i].value !== words[i].value) this.replaced.set(i, this.words[i].value);
          }
        } else {
          this.replaced.clear();
        }
        this.respaced = spacing ? same : -1;
        same = agreed;
      } else if (anchor || ++this.held <= 2) {
        // No safe join means a brief hold. Bound it even if the decoder
        // keeps changing the entire phrase and never finds a stable prefix.
        if (this.proposals.length === 2) this.proposals.shift();
        this.proposals.push(words);
        if (!anchor) return this.text;
        pending = true;
        // Keep casing and punctuation through the last common word.
        const {i, j, last} = anchor;
        text = this.text.slice(0, this.words[i + last].end) + text.slice(words[j + last].end);
        words = previewWords(text, seconds, this.words, elapsed);
        if (!words) return this.text;
        same = sameWords(words, this.words);
      }
    }
    if (!pending) {
      this.proposals.length = 0;
      if (same <= this.respaced) this.respaced = -1;
    }
    this.held = 0;
    this.confirmed = Math.max(0, same - 1);
    this.text = text;
    this.words = words;
    return text;
  }
}

// Only collapse repeated tokens where we really sent duplicate audio.
export function stitch(before, after, overlap) {
  if (!before || !after) return before || after;
  if (overlap) {
    const a = tokens(before).slice(-8), b = tokens(after).slice(0, 8);
    for (let n = Math.min(a.length, b.length); n > 0; n--) {
      if (!a.slice(-n).every((x, i) => x.value === b[i].value)) continue;
      return b[n] ? before + ' ' + after.slice(b[n].start) : before;
    }
  }
  return before + ' ' + after;
}

// Unit-cost word edit distance. Live alignment leaves the unread suffix free.
// The recognizer never receives the word list, titles, scores or alignments.
export function align(reference, heard, live = false) {
  const n = reference.length, m = heard.length;
  if (n > 1000 || m > 10000) throw new RangeError('This text is too long to compare.');
  const stride = n + 1;
  const paths = new Uint8Array((m + 1) * stride);
  let prev = new Uint16Array(stride), row = new Uint16Array(stride);
  for (let j = 1; j <= n; j++) { prev[j] = j; paths[j] = 2; }
  for (let i = 1; i <= m; i++) {
    row[0] = i;
    paths[i * stride] = 3;
    for (let j = 1; j <= n; j++) {
      const equal = heard[i - 1].value === reference[j - 1].value;
      let cost = prev[j - 1] + Number(!equal), action = Number(!equal);
      if (row[j - 1] + 1 < cost) { cost = row[j - 1] + 1; action = 2; }
      if (prev[j] + 1 < cost) { cost = prev[j] + 1; action = 3; }
      paths[i * stride + j] = action;
      row[j] = cost;
    }
    [prev, row] = [row, prev];
  }
  let end = n;
  if (live) {
    end = 0;
    for (let j = 1; j <= n; j++) {
      if (prev[j] < prev[end] || (prev[j] === prev[end] && j <= m)) end = j;
    }
  }
  let i = m, j = end, covered = 0;
  const edits = [], counts = [0, 0, 0, 0];
  while (i || j) {
    const op = paths[i * stride + j];
    counts[op]++;
    if (op === 0) covered ||= j;
    if (op !== 3) j--;
    if (op !== 2) i--;
    if (op !== 0) edits.push({ op, ref: j, hyp: i });
  }
  return {
    edits: edits.reverse(), correct: counts[0], changed: counts[1], missed: counts[2],
    extra: counts[3], total: n, next: covered, wer: n ? prev[end] / n : null
  };
}

// Only the end of a complete take can close a sentence. A clause in a
// preview or a chunk of a longer recording can legitimately end in a comma.
export function finishText(text) {
  if (!text.endsWith(',') || !/\s/u.test(text)) return text;
  return text.replace(/([\p{L}\p{N}]),$/u, '$1.');
}
