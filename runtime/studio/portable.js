// The same isolated worker shipped in the portable HTML. The local launcher
// serves its script separately to preserve the origin's script policy.
import {rate} from './speech.js';

let runtime, idle;
let memoryListener, wasmBytes, readBytes;

export function onWorkerMemory(listener) {
  memoryListener = listener;
}

function workerMemory(wasm, read) {
  if (wasmBytes === wasm && readBytes === read) return;
  wasmBytes = wasm;
  readBytes = read;
  memoryListener?.(wasm, read);
}

const packagedWorker = document.getElementById('offline-worker');
export const offline = !!packagedWorker;
let selectedModel;

export function chooseModel(file) {
  if (file.size !== Number(packagedWorker.dataset.bytes)) {
    throw new Error('Choose the matching Nano.bin that came with this page.');
  }
  releaseWorker();
  selectedModel = file;
}

function createRuntime() {
  if (!offline) return new Worker('/portable/worker.js');
  if (!selectedModel) throw new Error('Choose Nano.bin first.');
  const script = new Blob([packagedWorker.textContent], {type:'text/javascript'});
  const url = URL.createObjectURL(script);
  try { return new Worker(url); }
  finally { URL.revokeObjectURL(url); }
}

export function releaseWorker() {
  clearTimeout(idle);
  runtime?.terminate();
  runtime = null;
  workerMemory(null, null);
}

export function portableTranscribe(frames, signal) {
  signal.throwIfAborted();
  if (frames.length > 4 || frames.some(x => x.length > 16 * rate)) throw new Error('Unsupported audio length.');
  clearTimeout(idle);
  const worker = runtime ??= createRuntime();
  const {port1, port2} = new MessageChannel();
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => fail('The local model took too long. Retry this recording.'), 90000);
    function close() {
      clearTimeout(timeout);
      port1.close();
      signal.removeEventListener('abort', abort);
      worker.onmessage = worker.onerror = worker.onmessageerror = null;
    }
    function fail(message) {
      close();
      releaseWorker();
      reject(new Error(message));
    }
    const abort = () => fail('Recording canceled.');
    signal.addEventListener('abort', abort, {once:true});
    worker.onmessage = ({data}) => {
      if (worker !== runtime || signal.aborted) return;
      if (data.error) return fail(data.error);
      if (data.wasmBytes > 0) workerMemory(data.wasmBytes, data.readBytes);
      if (!data.done) return;
      close();
      idle = setTimeout(releaseWorker, 30000);
      resolve(data);
    };
    worker.onerror = worker.onmessageerror = event => {
      if (worker !== runtime) return;
      event.preventDefault();
      fail('The local model couldn’t start. Open this page in a browser with WebAssembly support.');
    };
    try {
      const parts = frames.map(x => [0, x.length]);
      worker.postMessage({parts, initial:frames, port:port2, file:selectedModel || {studio:true}},
        [port2, ...frames.map(x => x.buffer)]);
    } catch (error) {
      fail(error.message);
    }
  });
}
