import {levels, passages} from './passages.js';
import {rate, Segmenter, LivePreview, align, stitch, tokens, finishText} from './speech.js';
import {maxSeconds, microphone, readFile, wavBlob} from './capture.js';
import {portableTranscribe, releaseWorker, offline, chooseModel, onWorkerMemory} from './portable.js';
import {InferenceMeter, formatSpeed, formatMemory} from './metrics.js';

const $ = id => document.getElementById(id);
const record = $('record'), transcript = $('transcript'), preview = $('preview');
// A missing decorative asset should not leave broken-image UI in the reader.
for (const img of document.images) {
  if (img.complete && !img.naturalWidth) img.classList.add('unavailable');
  else img.addEventListener('error', () => img.classList.add('unavailable'), {once:true});
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const node = (tag, content) => {
  const el = document.createElement(tag);
  el.textContent = content;
  return el;
};
function getSetting(key) {
  try { return localStorage.getItem('pico.' + key); } catch { return null; }
}
function remember(key, value) {
  try { localStorage.setItem('pico.' + key, value); } catch { /* Private tabs may disable storage. */ }
}
function setStatus(text) {
  $('status').querySelector('span').textContent = text;
}
function announce(message = '', retry = null) {
  $('notice').textContent = message;
  $('notice').hidden = !message;
  $('retry').hidden = !retry;
  $('retry').onclick = retry;
  $('dismiss').hidden = !message || !!retry;
}
$('dismiss').onclick = () => announce();
const idleStatus = 'Audio stays on this device';
let state = 'loading', ready = false, portable = false, current, reference, wordElements, report;
let active = null, result = null;

function showSpeed(speed) {
  if (!$('speed')) return;
  $('speed').textContent = formatSpeed(speed);
  $('speed').title = 'Unique audio processed in this take divided by recognition time, including repeated previews and worker startup. Excludes idle time and the model download.';
}

function showMemory(wasm, bytes, read) {
  if ($('memory-label')) $('memory-label').textContent = wasm ? 'Wasm memory' : 'Server RAM';
  if ($('memory')) {
    $('memory').textContent = formatMemory(bytes);
    $('memory').title = wasm
      ? 'Allocated WebAssembly linear memory only. Excludes the browser, read buffers and model cache. The worker closes after 30 seconds idle.'
      : 'Windows server working set at startup or after the latest request. Excludes the browser and GPU memory.';
  }
  if ($('read-buffer-row')) $('read-buffer-row').hidden = !(wasm && read > 0);
  if ($('read-buffer')) {
    $('read-buffer').textContent = formatMemory(read);
    $('read-buffer').title = 'Largest individual model read buffer observed in this worker. Temporary, separate from linear memory.';
  }
}
onWorkerMemory((bytes, read) => {
  if (portable) showMemory(true, bytes, read);
});
const values = [.8, .9, 1, 1.12, 1.25, 1.45, 1.65];
let textSize = Number(getSetting('text-size') ?? 2);
if (!values[textSize]) textSize = 2;

function controls(next) {
  state = next;
  document.body.dataset.state = state;
  const busy = !!active;
  const label = {
    loading: 'Starting…', unavailable: 'Reconnect', selecting: 'Choose Nano.bin', idle: 'Start recording',
    opening: 'Cancel', listening: 'Stop recording', finishing: 'Cancel',
    importing: 'Cancel', done: 'New take'
  }[state];
  record.querySelector('use').setAttribute('href', busy ? '#i-stop' : next === 'selecting' ? '#i-open' : '#i-mic');
  record.querySelector('span').textContent = label;
  record.disabled = state === 'loading';
  $('open-file').disabled = busy || !ready;
  if (offline) $('model-picker').disabled = busy;
  for (const id of ['prev','choose','next']) $(id).disabled = busy;
  $('studio').disabled = busy;
  $('mic-tools').hidden = !!result && !busy;
  $('actions').hidden = !result || busy;
  $('copy').hidden = !result?.text || busy;
  $('caption').textContent = result && !busy ? 'Transcript' : 'Live transcript';
  $('lake').hidden = busy || !!result;
  $('status').querySelector('use').setAttribute('href', state === 'listening' ? '#i-mic' : '#i-safe');
}

function guide(studio) {
  $('guide-title').textContent = studio ? 'Studio mic' : 'Reading with Pico Scribe';
  $('reader-guide').hidden = studio;
  $('studio-guide').hidden = !studio;
  $('guide').showModal();
}
$('about').onclick = () => guide(false);
$('mic-help').onclick = () => guide(true);
for (const close of document.querySelectorAll('[data-close]')) {
  close.onclick = () => close.closest('dialog').close();
}

function changeSize(step) {
  textSize = Math.max(0, Math.min(values.length - 1, textSize + step));
  document.documentElement.style.setProperty('--voice', values[textSize]);
  $('smaller').disabled = textSize === 0;
  $('larger').disabled = textSize === values.length - 1;
  remember('text-size', String(textSize));
  const currentWord = $('passage').querySelector('.here');
  if (currentWord) follow(currentWord);
}
$('smaller').onclick = () => changeSize(-1);
$('larger').onclick = () => changeSize(1);
$('studio').checked = getSetting('studio') === 'true';
$('studio').onchange = () => remember('studio', String($('studio').checked));

function wordCount(size) { return size === 1 ? '1 word' : size + ' words'; }

function selectPassage(item) {
  current = item;
  const index = passages.indexOf(item);
  if (index >= 0) remember('passage', String(index));
  $('title').textContent = item.title;
  reference = tokens(item.text);
  wordElements = [];
  const paragraphs = item.text.split(/\n+/).map(text => {
    const p = document.createElement('p');
    let offset = 0;
    for (const {word, start, end} of tokens(text)) {
      const span = node('span', word);
      p.append(text.slice(offset, start), span);
      wordElements.push(span);
      offset = end;
    }
    p.append(text.slice(offset));
    return p;
  });
  $('passage').replaceChildren(...paragraphs);
  $('meta').textContent = item.level + '  ·  ' + wordCount(reference.length);
  $('page').scrollTop = 0;
  if (result) compare(false);
}

function advance(delta) {
  const i = passages.indexOf(current);
  selectPassage(passages[((i === -1 && delta < 0 ? 0 : i) + delta + passages.length) % passages.length]);
}
$('next').onclick = () => advance(1);
$('prev').onclick = () => advance(-1);
$('choose').onclick = event => {
  $('search').value = '';
  $('difficulty').value = '';
  listPassages();
  const touch = event.detail > 0 && matchMedia('(pointer: coarse)').matches;
  $('search').autofocus = !touch;
  $('library').showModal();
  const selected = $('choices').querySelector('[aria-current]');
  if (selected) selected.scrollIntoView({block:'nearest'});
};
for (const level of levels) $('difficulty').add(new Option(level, level));
function listPassages() {
  const search = $('search').value.trim().toLowerCase();
  const level = $('difficulty').value;
  const available = passages.filter(item => (!level || level === item.level) &&
    (item.title + ' ' + item.text).toLowerCase().includes(search));
  $('found').textContent = available.length + (available.length === 1 ? ' passage' : ' passages');
  $('choices').replaceChildren(...available.map(item => {
    const choose = document.createElement('button');
    const label = node('span', item.title);
    if (item === current) {
      choose.setAttribute('aria-current', 'true');
      const check = $('copy').querySelector('svg').cloneNode(true);
      check.querySelector('use').setAttribute('href', '#i-check');
      label.prepend(check);
    }
    choose.append(label, node('span', item.level + ' · ' + wordCount(tokens(item.text).length)));
    choose.onclick = () => { selectPassage(item); $('library').close(); };
    return choose;
  }));
  if (!available.length) $('choices').append(node('p', 'No matches. Try a different word or reading level.'));
}
$('search').oninput = $('difficulty').onchange = listPassages;
$('own').onclick = () => {
  $('custom-error').textContent = '';
  $('custom').showModal();
};
$('use').onclick = () => {
  const text = $('draft').value.trim();
  const count = tokens(text).length;
  if (!count || count > 1000 || text.length > 15000) {
    $('custom-error').textContent = !count ? 'Add a few words first.' : 'Use up to 1,000 words and 15,000 characters.';
    $('draft').focus();
    return;
  }
  selectPassage({title:'My passage', level:'Custom', text});
  $('custom').close();
  $('library').close();
};

function follow(word) {
  const page = $('page');
  const rect = page.getBoundingClientRect(), box = word.getBoundingClientRect();
  if (box.top < rect.top || box.bottom > rect.bottom - 12) {
    page.scrollBy({top:box.top - rect.top - rect.height * .35, behavior:reduced.matches ? 'instant' : 'smooth'});
  }
}
function highlight(index = -1) {
  wordElements.forEach((el, i) => {
    const c = i < index ? 'spoken' : i === index ? 'here' : '';
    if (el.className !== c) el.className = c;
  });
  if (wordElements[index]) follow(wordElements[index]);
}
function showText(text, fallback = '') {
  const nearEnd = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 60;
  $('hint').textContent = fallback;
  $('hint').hidden = !!text;
  transcript.hidden = !text;
  transcript.textContent = text;
  if (nearEnd) transcript.scrollTop = transcript.scrollHeight;
}
function compare(direct) {
  highlight();
  report = null;
  $('score').hidden = true;
  if (!result?.text || result.error) return;
  const heard = tokens(result.text);
  if (heard.length > 10000) return;
  report = {...align(reference, heard), heard};
  $('score').hidden = false;
  $('review').firstChild.textContent = direct ? 'Review words ' : 'Compare with passage ';
  $('summary').textContent = direct ? report.correct + ' of ' + report.total + ' matched · ' + percent(report.wer) + ' WER' : '';
  if (direct) {
    for (const edit of report.edits) {
      if (edit.op === 1) wordElements[edit.ref].className = 'changed';
      if (edit.op === 2) wordElements[edit.ref].className = 'missing';
    }
  }
}
const percent = value => (Math.round(value * 1000) / 10) + '%';
$('review').onclick = () => {
  if (!report) return;
  const host = $('review-body');
  host.replaceChildren(
    node('strong', percent(report.wer) + ' word error rate'),
    node('p', report.correct + ' of ' + report.total + ' words matched in “' + current.title + '”.'),
    node('p', report.changed + ' changed · ' + report.missed + ' missing · ' + report.extra + ' extra'),
    node('small', (result.count / rate).toFixed(1) + ' s of audio · ' +
      Math.max(1, Math.round(result.elapsed)).toLocaleString() + ' ms ' +
      (result.measuredFromStop ? 'from stop to result' : 'to process the recording'))
  );
  if (report.edits.length) {
    const table = document.createElement('table');
    const heading = table.createTHead().insertRow();
    for (const title of ['Difference','Passage','Transcript']) heading.append(node('th',title));
    const rows = table.createTBody();
    for (const {op,ref,hyp} of report.edits) {
      const row = rows.insertRow();
      const label = row.insertCell();
      label.append(['','Changed','Missing','Extra'][op]);
      const position = op === 3 ? (ref === 0 ? 'At start' : 'After word ' + ref) : 'Word ' + (ref + 1);
      label.append(node('span', position));
      row.insertCell().textContent = op === 3 ? '—' : reference[ref].word;
      row.insertCell().textContent = op === 2 ? '—' : report.heard[hyp].word;
    }
    host.append(table);
  }
  $('review-sheet').showModal();
  host.scrollTop = 0;
};

const meter = $('level'), ctx = meter.getContext('2d');
const amplitudes = new Float32Array(160);
function drawLevel() {
  const width = meter.clientWidth;
  if (!width || reduced.matches) return;
  if (meter.width !== width * 2) meter.width = width * 2;
  ctx.clearRect(0, 0, meter.width, meter.height);
  const bars = Math.min(160, Math.floor(width / 5));
  const xStep = meter.width / bars;
  ctx.lineCap = 'round';
  ctx.lineWidth = 4;
  for (let i = 0; i < bars; i++) {
    const value = amplitudes[160 - bars + i];
    const x = (i + .5) * xStep;
    ctx.strokeStyle = value > .05 ? '#086359' : '#96aba1';
    ctx.beginPath();
    ctx.moveTo(x, 44 - value * 38);
    ctx.lineTo(x, 44 + value * 38 + .5);
    ctx.stroke();
  }
}
new ResizeObserver(drawLevel).observe(meter);
reduced.addEventListener('change', drawLevel);
function sampleLevel(samples) {
  if (reduced.matches) return;
  let power = 0;
  for (let i = 0; i < samples.length; i++) power += samples[i] ** 2;
  amplitudes.copyWithin(0, 1);
  amplitudes[159] = Math.min(1, 3 * (power / samples.length) ** .33);
  drawLevel();
}
function updateClock(samples) {
  const seconds = Math.floor(samples / rate);
  const formatted = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
  if ($('clock').textContent !== formatted) {
    $('clock').textContent = formatted;
    $('clock').dateTime = 'PT' + seconds + 'S';
  }
}

async function request(url, options = {}, timeout = 30000) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  options.signal?.throwIfAborted();
  options.signal?.addEventListener('abort', abort, {once:true});
  const timer = setTimeout(abort, timeout);
  try {
    const response = await fetch(url, {...options, signal:controller.signal, cache:'no-store', redirect:'error'});
    const body = await response.json();
    if (!response.ok || body.error) throw new Error(body.error || 'The local recognizer couldn’t process this audio.');
    return body;
  } catch (error) {
    if (controller.signal.aborted || error instanceof TypeError) {
      throw new Error('Pico Scribe isn’t responding. Check the local launcher and retry.');
    }
    throw error;
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener('abort', abort);
  }
}
async function connect() {
  ready = false;
  showSpeed();
  showMemory(offline);
  controls('loading');
  announce();
  setStatus('Starting Pico Scribe…');
  try {
    if (offline) {
      if (!globalThis.WebAssembly || !globalThis.Worker) throw new Error('Open this page in a browser with WebAssembly support.');
      portable = true;
      ready = false;
      controls('selecting');
      setStatus(idleStatus);
      showText('', 'Choose the matching Nano.bin once per tab. Then read aloud or open a recording.');
      return;
    }
    let status = await request('/api/status', {}, 6000);
    for (let attempt = 0; !status.ready && !status.portable && attempt < 12; attempt++) {
      await new Promise(resolve => setTimeout(resolve, Math.min(250 * 2 ** attempt, 2000)));
      status = await request('/api/status', {}, 6000);
    }
    portable = !status.ready && status.portable === true;
    showMemory(portable, portable ? null : status.working_set_bytes);
    if (!status.ready && !portable) throw new Error('The local model is still loading. Reconnect in a moment.');
    if (portable && (!globalThis.WebAssembly || !globalThis.Worker)) {
      throw new Error('Use a browser with WebAssembly to run the local model on this device.');
    }
    ready = true;
    controls('idle');
    setStatus(idleStatus);
  } catch (error) {
    controls('unavailable');
    announce(error.message);
    setStatus('Local model unavailable');
  }
}

// One in-flight operation, one replaceable partial and ordered final segments.
// Under load we can skip an old preview but must transcribe each complete phrase.
function enqueue(take, segment) {
  if (active !== take || take.error) return;
  // Segmenter emits synchronously before discarding context. This locates
  // the buffer exactly even when the VAD skipped silence or chose a seam.
  segment.start = take.segmenter.total - take.segmenter.used;
  if (segment.final) take.phrases++;
  if (!take.queue.at(-1)?.final && take.queue.length) take.queue.pop();
  take.queue.push(segment);
  if (!take.processing) take.processing = drain(take);
}
async function drain(take) {
  try {
    while (active === take && take.queue.length) {
      const segment = take.queue.shift();
      const samples = segment.audio.length; // The portable worker transfers the buffer.
      const batch = [segment];
      // The portable worker can share one layer read across up to four final
      // phrases. Keep any overlapped seam separate for text alignment.
      if (portable && segment.final) {
        while (batch.length < 4 && take.queue[0]?.final && !take.queue[0].overlap) {
          batch.push(take.queue.shift());
        }
      }
      const frames = batch.map(item => item.audio);
      const timing = take.meter.start(batch);
      const response = portable ? await portableTranscribe(frames, take.controller.signal) : await request('/api/transcribe', {
        method: 'POST', headers: {'Content-Type':'application/octet-stream'},
        body: segment.audio, signal: take.controller.signal
      });
      if (active !== take || take.controller.signal.aborted) return;
      if (typeof response.text !== 'string') throw new Error('The local recognizer returned an invalid transcript. Retry this take.');
      take.meter.complete(timing);
      showSpeed(take.meter.speed);
      if (!portable) showMemory(false, response.working_set_bytes);
      const raw = response.text.trim();
      const phrase = segment.final ? raw : (take.preview ??= new LivePreview()).update(raw, samples);
      const text = stitch(take.committed, phrase, segment.overlap);
      if (segment.final) {
        take.preview = null;
        take.committed = text;
        take.completed += frames.length;
        if (state === 'finishing' && take.completed < take.phrases) {
          setStatus('Transcribing phrase ' + (take.completed + 1) + ' of ' + take.phrases);
        }
        $('spoken-phrase').textContent = response.text;
      }
      if (text !== take.rendered) {
        take.rendered = text;
        showText(text, 'Listening for speech…');
        if (take.mic && state === 'listening') {
          const words = tokens(text);
          if (words.length <= 10000) highlight(align(reference, words, true).next);
        }
      }
    }
  } catch (error) {
    if (active !== take) return;
    take.error = error.message;
    take.queue.length = 0;
    if (state === 'listening') void finish(take);
  } finally {
    take.processing = null;
  }
}

function begin(kind) {
  const take = {
    controller: new AbortController(), mic: kind === 'mic', queue: [], chunks: [],
    committed: '', rendered: '', error: '', count: 0, processing: null, note: '',
    phrases: 0, completed: 0, start: performance.now(), meter: new InferenceMeter()
  };
  active = take;
  showSpeed();
  take.segmenter = new Segmenter(segment => enqueue(take, segment), take.mic, portable ? 15 * rate : undefined);
  announce();
  $('score').hidden = true;
  $('spoken-phrase').textContent = '';
  $('page').scrollTop = 0;
  toggleMeter();
  highlight();
  return take;
}
function toggleMeter() {
  amplitudes.fill(0);
  drawLevel();
}
function receive(take, data) {
  if (active !== take || take.count >= maxSeconds * rate) return;
  const samples = data.subarray(0, maxSeconds * rate - take.count);
  take.count += samples.length;
  take.chunks.push(samples);
  take.segmenter.push(samples);
  sampleLevel(samples);
  updateClock(take.count);
  if (state === 'listening' && take.segmenter.speaking !== take.voiced) {
    take.voiced = take.segmenter.speaking;
    setStatus(take.voiced ? 'Recording · Voice detected' : 'Recording · Listening for speech');
  }
  if (take.count === maxSeconds * rate && state === 'listening') {
    take.note = 'Recording stopped at the 10-minute limit.';
    void finish(take);
  }
}
async function startMic() {
  const take = begin('mic');
  controls('opening');
  setStatus('Waiting for mic access…');
  showText('', 'Allow microphone access to start. Wait for the recording button to change before you read.');
  try {
    take.input = await microphone({
      studio: $('studio').checked, signal:take.controller.signal,
      receive: data => receive(take, data),
      onLoss: () => {
        if (active === take) {
          take.note = 'Mic disconnected. This take ends at the last audio received.';
          void finish(take);
        }
      }
    });
    if (active !== take) return;
    controls('listening');
    highlight(0);
    setStatus('Recording · Listening for speech');
    showText('', 'Listening… Take your time. You can pause between lines.');
  } catch (error) {
    if (active !== take) return;
    cancel();
    announce(error.message);
  }
}

async function loadFile(file) {
  preview.pause();
  const take = begin('file');
  controls('importing');
  setStatus('Opening audio…');
  showText('', 'Opening your recording…');
  try {
    const pcm = await readFile(file, take.controller.signal);
    if (active !== take) return;
    take.chunks = [pcm];
    take.count = pcm.length;
    updateClock(pcm.length);
    await transcribeFile(take);
  } catch (error) {
    if (active !== take) return;
    cancel();
    announce(error.message);
  }
}

async function transcribeFile(take) {
  setStatus('Transcribing audio…');
  showText('', 'Listening to your recording…');
  // Yield between sections when scanning a long recording for speech.
  for (const chunk of take.chunks) {
    for (let offset = 0; offset < chunk.length; offset += rate * 8) {
      if (active !== take || take.error) break;
      take.segmenter.push(chunk.subarray(offset, offset + rate * 8));
      if (offset + rate * 8 < chunk.length) await new Promise(resolve => setTimeout(resolve, 0));
    }
  }
  await finish(take);
}

async function finish(take) {
  if (active !== take || state === 'finishing') return;
  if (take.input) take.start = performance.now();
  controls('finishing');
  setStatus('Finishing transcript…');
  try {
    await take.input?.stop();
    if (active !== take) return;
    take.segmenter.finish();
    if (take.phrases - take.completed > 1) {
      setStatus('Transcribing phrase ' + (take.completed + 1) + ' of ' + take.phrases);
    }
    await take.processing;
  } catch (error) {
    take.error = error.message;
  }
  if (active !== take) return;
  take.controller.abort();
  active = null;
  if (!take.count) {
    reset();
    announce(take.note || 'No audio arrived. Check the microphone and try again.');
    return;
  }
  const url = URL.createObjectURL(wavBlob(take.chunks, take.count));
  if (result) releasePreview();
  result = {
    url, text:take.error ? take.committed : finishText(take.committed), error:take.error, count:take.count, mic:take.mic,
    speed: take.error ? null : take.meter.speed,
    retry: take.error ? take.chunks : null, elapsed: performance.now() - take.start, measuredFromStop: !!take.input
  };
  showSpeed(result.speed);
  preview.src = $('save').href = url;
  controls('done');
  showText(result.text, result.error ? 'You can replay this recording or retry the transcript.' :
    'No speech recognized. Check the mic or try a different recording.');
  compare(take.mic);
  setStatus((take.mic ? 'Mic off' : 'File processed') + ' · ' + idleStatus);
  if (take.error) announce(take.error + ' This transcript may be incomplete.', retryTake);
  else if (take.note) announce(take.note);
  else if (take.mic && $('studio').checked && take.input && !take.input.suppressing) {
    setStatus('Studio filters applied · Browser noise suppression unavailable');
  }
}

async function retryTake() {
  const prior = result;
  if (!prior?.retry || active) return;
  preview.pause();
  const take = begin('retry');
  controls('importing');
  take.chunks = prior.retry;
  take.count = prior.count;
  take.mic = prior.mic;
  await transcribeFile(take);
}

function releasePreview() {
  preview.pause();
  preview.removeAttribute('src');
  preview.load();
  $('save').removeAttribute('href');
  if (result) URL.revokeObjectURL(result.url);
  result = report = null;
}
function reset() {
  releasePreview();
  showSpeed();
  highlight();
  $('page').scrollTop = 0;
  announce();
  controls('idle');
  setStatus(idleStatus);
  $('score').hidden = true;
  $('spoken-phrase').textContent = '';
  $('review-body').replaceChildren();
  $('summary').textContent = '';
  updateClock(0);
  toggleMeter();
  showText('', 'Start recording and read aloud at your own pace. Your words will appear here.');
}
function cancel() {
  if (!active) return;
  active.controller.abort();
  active = null;
  if (!result) { reset(); return; }
  controls('done');
  showSpeed(result.speed);
  updateClock(result.count);
  showText(result.text, result.error ? 'Your audio is ready to retry.' : 'No speech recognized.');
  compare(result.mic);
  if (result.error) announce(result.error, retryTake);
  setStatus('Mic off · ' + idleStatus);
}

record.onclick = () => {
  if (state === 'selecting') return $('model').click();
  if (state === 'unavailable') return void connect();
  if (state === 'listening') return void finish(active);
  if (active) return cancel();
  if (result) return confirmChange(false);
  if (ready) void startMic();
};
if (offline) {
  $('model-picker').onclick = () => {
    $('guide').close();
    $('model').click();
  };
  $('model').onchange = () => {
    const file = $('model').files[0];
    $('model').value = '';
    if (!file || active) return;
    try {
      chooseModel(file);
      ready = true;
      if (!result) reset();
      else {
        controls('done');
        announce(result.error ? 'Model selected. Retry this take.' : '', result.error ? retryTake : null);
        setStatus(idleStatus);
      }
    } catch (error) {
      announce(error.message, result?.error ? retryTake : null);
    }
  };
}
let replacingFile = false;
function confirmChange(file) {
  replacingFile = file;
  $('replace-title').textContent = file ? 'Replace this take?' : 'Clear this take?';
  $('confirm-clear').textContent = file ? 'Choose file' : 'Clear take';
  $('replace').showModal();
}
$('clear').onclick = () => confirmChange(false);
$('confirm-clear').onclick = () => {
  $('replace').close();
  if (replacingFile) {
    $('file').click();
    return;
  }
  reset();
  record.focus();
};
$('open-file').onclick = () => {
  if (result) return confirmChange(true);
  $('file').click();
};
$('file').onchange = () => {
  const file = $('file').files[0];
  $('file').value = '';
  if (file && !active) void loadFile(file);
};
$('copy').onclick = async () => {
  if (!result?.text) return;
  try {
    await navigator.clipboard.writeText(result.text);
    setStatus('Transcript copied');
  } catch {
    const selection = getSelection();
    selection.selectAllChildren(transcript);
    setStatus('Text selected. Use your device’s Copy command.');
  }
};
window.addEventListener('pagehide', () => {
  active?.controller.abort();
  active = null;
  releaseWorker();
  reset();
  $('draft').value = '';
  $('search').value = '';
  if (!passages.includes(current)) selectPassage(passages[Number(getSetting('passage'))] || passages[0]);
});
window.addEventListener('pageshow', event => {
  if (event.persisted) { reset(); void connect(); }
});

changeSize(0);
selectPassage(passages[Number(getSetting('passage'))] || passages[0]);
void connect();

