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

async function fetchModel(signal) {
  let file, writer;
  // Stream to private browser storage when supported. When a private tab or
  // storage quota blocks it, concatenate verified blobs for this tab only.
  try {
    const {usage, quota} = await navigator.storage.estimate();
    if (quota - usage > modelPlan.size * 1.1) {
      const dir = await modelDirectory(true);
      file = await dir.getFileHandle(modelPlan.file, {create:true});
      writer = await file.createWritable();
    }
  } catch { /* Blob fallback below */ }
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
    for (const part of modelPlan.parts) {
      signal.throwIfAborted();
      setStatus('Loading model · ' + Math.floor(100 * bytes / modelPlan.size) + '%');
      const response = await fetch(part.path, {
        credentials:'omit', mode:'same-origin', redirect:'error', signal
      });
      if (!response.ok) throw Error('The model download stopped.');
      const blob = await response.blob();
      await digestPart(blob, part);
      signal.throwIfAborted();
      if (writer) await writer.write(blob);
      else parts.push(blob);
      bytes += blob.size;
      displaySize();
    }
    if (writer) {
      await writer.close();
      writer = null;
      return await file.getFile();
    }
    return new File(parts, 'Nano.bin');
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
      announce('The model couldn’t load. Check your connection and free space, or choose a downloaded Nano.bin in Reading help.', () => prepareModel(true));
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
