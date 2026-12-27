// This code runs only in the hosted studio. A visitor explicitly requests
// the model. The recognizer receives a local File and never sees a URL.
const modelPlan = __PLAN__;
let transfer;

async function modelDirectory(create) {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('pico-scribe', {create});
}

async function digestPart(part, expected) {
  if (part.size !== expected.size) throw Error('Incomplete model download.');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', await part.arrayBuffer()));
  const hex = Array.from(digest, x => x.toString(16).padStart(2, '0')).join('');
  if (hex !== expected.sha256) throw Error('Model verification failed.');
}

async function cachedModel(signal) {
  if (selectedModel) return selectedModel;
  if (!navigator.storage?.getDirectory) return null;
  try {
    const dir = await modelDirectory(false);
    const file = await (await dir.getFileHandle(modelPlan.file)).getFile();
    if (file.size !== modelPlan.size) return null;
    let at = 0;
    setStatus('Checking saved model…');
    for (const part of modelPlan.parts) {
      signal.throwIfAborted();
      await digestPart(file.slice(at, at + part.size), part);
      at += part.size;
    }
    return file;
  } catch (e) {
    signal.throwIfAborted();
    return null;
  }
}

// A dropped connection must not discard previously verified parts. Keep retries
// bounded, abortable, and distinguish a permanent HTTP error from a transient one.
const PART_ATTEMPTS = 3;
const PART_TIMEOUT_MS = 120000;

class DownloadError extends Error {
  constructor(message, retryable = true) {
    super(message);
    this.retryable = retryable;
  }
}

class StorageError extends Error {}

function retryDelay(ms, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', cancel);
      resolve();
    }, ms);
    function cancel() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener('abort', cancel, {once:true});
  });
}

async function downloadPart(part, index, signal, preferCache) {
  const label = 'Part ' + (index + 1) + '/' + modelPlan.parts.length;
  for (let attempt = 0; attempt < PART_ATTEMPTS; attempt++) {
    signal.throwIfAborted();
    const request = new AbortController();
    const cancel = () => request.abort(signal.reason);
    signal.addEventListener('abort', cancel, {once:true});
    const timer = setTimeout(() => request.abort(new DownloadError('Download timed out.')), PART_TIMEOUT_MS);
    let failure;
    try {
      const response = await fetch(part.path, {
        credentials:'omit', mode:'same-origin', redirect:'error', signal:request.signal,
        cache:attempt ? 'reload' : preferCache ? 'force-cache' : 'default'
      });
      if (!response.ok) {
        const status = response.status;
        throw new DownloadError('HTTP ' + status + '.', status === 408 || status === 429 || status >= 500);
      }
      const blob = await response.blob();
      await digestPart(blob, part);
      signal.throwIfAborted();
      return blob;
    } catch (error) {
      signal.throwIfAborted();
      failure = request.signal.aborted ? request.signal.reason : error;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', cancel);
    }
    if (failure?.retryable === false || attempt === PART_ATTEMPTS - 1) {
      // All messages are shown locally. Preserve useful browser error names and
      // messages, not stack traces or arbitrary response bodies.
      const reason = failure?.message || failure?.name || 'Network error.';
      throw new DownloadError(label + ': ' + reason, false);
    }
    setStatus(label + ' · retrying (' + (attempt + 2) + '/' + PART_ATTEMPTS + ')');
    await retryDelay(350 * (attempt + 1), signal);
  }
}

async function fetchModel(signal, useStorage = true) {
  let file, writer;
  // Stream to private browser storage when supported. When a private tab or
  // storage quota blocks it, concatenate verified blobs for this tab only.
  if (useStorage) {
    try {
      const {usage, quota} = await navigator.storage.estimate();
      if (quota - usage > modelPlan.size * 1.1) {
        const dir = await modelDirectory(true);
        file = await dir.getFileHandle(modelPlan.file, {create:true});
        writer = await file.createWritable();
      }
    } catch { /* Blob fallback below */ }
  }
  const parts = [];
  let bytes = 0;
  try {
    const progress = $('download-progress');
    progress.max = modelPlan.size;
    function displaySize() {
      progress.value = bytes;
      $('download-size').textContent = Math.round(bytes / 1e6) + ' / ' + modelPlan.megabytes + ' MB verified';
    }
    displaySize();
    $('transfer').hidden = false;
    for (const [index, part] of modelPlan.parts.entries()) {
      signal.throwIfAborted();
      setStatus('Loading model · ' + Math.floor(100 * bytes / modelPlan.size) + '%');
      const blob = await downloadPart(part, index, signal, !useStorage);
      signal.throwIfAborted();
      if (writer) {
        try { await writer.write(blob); }
        catch (error) { throw new StorageError('Browser storage write failed.', {cause:error}); }
      } else parts.push(blob);
      bytes += blob.size;
      displaySize();
    }
    signal.throwIfAborted();
    if (writer) {
      try {
        await writer.close();
        writer = null;
        const result = await file.getFile();
        if (result.size !== modelPlan.size) throw Error('Incomplete saved model.');
        return result;
      } catch (error) {
        throw new StorageError('Browser storage could not finish saving.', {cause:error});
      }
    }
    return new File(parts, 'Nano.bin');
  } catch (error) {
    signal.throwIfAborted();
    if (!(error instanceof StorageError) || !useStorage) throw error;
    // Abort the unfinished file BEFORE trying the no-storage path. The normal
    // path still streams one 12 MiB blob at a time; fallback may reuse the
    // browser's HTTP cache, with every part re-verified regardless.
    if (writer) await writer.abort().catch(() => {});
    writer = null;
    setStatus('Browser storage unavailable · loading for this tab only');
    return await fetchModel(signal, false);
  } finally {
    if (writer) await writer.abort().catch(() => {});
  }
}

function offerModel() {
  controls('selecting');
  setStatus(idleStatus);
  showText('', 'Load the ' + modelPlan.megabytes + ' MB model, then read aloud or open an audio file. Your browser can save the model for next time.');
}

async function prepareModel(download) {
  transfer?.abort();
  const controller = new AbortController();
  transfer = controller;
  const signal = controller.signal;
  $('model-picker').disabled = true;
  announce();
  try {
    if (download) {
      controls('fetching');
      $('model-picker').disabled = true;
      showText('', 'Downloading and checking the model. You can cancel at any time.');
    }
    const model = download ? await fetchModel(signal) : await cachedModel(signal);
    if (signal.aborted) return;
    if (!model) return offerModel();
    chooseModel(model);
    ready = true;
    reset();
  } catch (error) {
    if (transfer !== controller) return;
    offerModel();
    if (!signal.aborted) {
      const detail = error instanceof DownloadError ? error.message : (error?.message || error?.name || 'Unknown error.');
      announce('The model couldn’t load. ' + detail + ' Retry, or choose a downloaded Nano.bin in Reading help.', () => prepareModel(true));
    }
  } finally {
    if (transfer === controller) {
      $('transfer').hidden = true;
      transfer = null;
      $('model-picker').disabled = false;
      if (signal.aborted && state === 'fetching') offerModel();
    }
  }
}
