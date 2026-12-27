// On narrow screens, keep the names visible while switching the measured column.
const metric = document.querySelector('#metric');
function selectMetric() {
  for (const row of document.querySelectorAll('#results tr')) {
    for (const cell of row.cells) {
      cell.classList.toggle('secondary', cell.cellIndex > 0 && cell.cellIndex + 1 !== Number(metric.value));
    }
  }
}
metric.parentElement.hidden = false;
metric.addEventListener('change', selectMetric);
window.addEventListener('pageshow', selectMetric);
selectMetric();

// Shape the duration control like a waveform. No recording is loaded.
const estimate = document.querySelector('#estimate');
const range = document.querySelector('#minutes');
const duration = document.querySelector('#length');
const elapsed = document.querySelector('#elapsed');
const wave = document.querySelector('#wave');
const ns = wave.namespaceURI;
function draw() {
  const count = Math.max(70, Math.floor(wave.clientWidth / 4));
  let seed = 1123;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  let path = '';
  for (let i = 0; i < count; i++) {
    const x = (i + 0.5) / count;
    const pulse = Math.abs(Math.sin(29 * x + Math.sin(20 * x))) ** 1.6;
    const detail = Math.abs(Math.sin(97 * x + Math.cos(48 * x)));
    const height = 1.25 + pulse * (15 + detail * 31) * (.32 + .68 * random());
    path += 'M'+(x * 1200).toFixed(2)+' '+(50-height).toFixed(2)+'v'+(height * 2).toFixed(2);
  }
  const ink = document.createElementNS(ns, 'path');
  ink.setAttribute('d', path);
  ink.setAttribute('stroke-width', 650 / count);
  ink.setAttribute('stroke', 'url(#selection)');
  wave.querySelector('path')?.remove();
  wave.append(ink);
}
const defs = document.createElementNS(ns,'defs');
const gradient = document.createElementNS(ns,'linearGradient');
gradient.id = 'selection';
const stops = ['#09584f', '#a6bdb2'].map(color => {
  const stop = document.createElementNS(ns, 'stop');
  stop.setAttribute('stop-color', color);
  gradient.append(stop);
  return stop;
});
defs.append(gradient);
wave.append(defs);
function measure() {
  const n = range.valueAsNumber;
  const percent = 100 * (n - 1) / 119 + '%';
  const seconds = (n * 60 / 177.7557876740469).toFixed(1);
  estimate.style.setProperty('--at', percent);
  for (const stop of stops) stop.setAttribute('offset', percent);
  duration.textContent = n + ' min';
  elapsed.textContent = seconds + ' s';
  range.setAttribute('aria-valuetext', n + (n === 1 ? ' minute' : ' minutes') + ', about ' + seconds + ' seconds of processing');
}
estimate.hidden = false;
range.addEventListener('input', measure);
window.addEventListener('pageshow', measure);
measure();
draw();
if (window.ResizeObserver) new ResizeObserver(draw).observe(wave);
