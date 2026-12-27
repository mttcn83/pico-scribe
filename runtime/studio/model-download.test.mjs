import assert from 'node:assert/strict';
import {createHash, webcrypto} from 'node:crypto';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const loader = readFileSync(new URL('../../web/load-model.js', import.meta.url), 'utf8');
const payloads = [Buffer.from('first'), Buffer.from('second'), Buffer.from('third')];
const plan = {
  file: 'test.bin', megabytes: 1, size: payloads.reduce((n, p) => n + p.length, 0),
  parts: payloads.map((p, i) => ({
    path: 'model/part-' + i, size: p.length,
    sha256: createHash('sha256').update(p).digest('hex')
  }))
};

function harness({fetchPart, storage, timeoutMs = 120000} = {}) {
  const calls = [], fields = new Map(), statuses = [];
  const context = vm.createContext({
    Blob, File, Uint8Array, AbortController, crypto:webcrypto,
    navigator:{storage}, selectedModel:null,
    fetch:async (path, options) => {
      calls.push({path, cache:options.cache});
      const index = Number(path.split('-').at(-1));
      if (fetchPart) return fetchPart(index, options, calls);
      return new Response(payloads[index]);
    },
    $:id => {
      if (!fields.has(id)) fields.set(id, {});
      return fields.get(id);
    },
    setStatus:status => statuses.push(status),
    setTimeout:(fn, ms) => setTimeout(fn, ms < 2000 ? 1 : ms),
    clearTimeout
  });
  vm.runInContext(loader.replace('__PLAN__', JSON.stringify(plan)).replace('PART_TIMEOUT_MS = 120000', 'PART_TIMEOUT_MS = ' + timeoutMs), context);
  return {fetch:signal => context.fetchModel(signal), cached:signal => context.cachedModel(signal), calls, statuses};
}

const signal = () => new AbortController().signal;
const expected = Buffer.concat(payloads);
const asBuffer = async blob => Buffer.from(await blob.arrayBuffer());

test('all verified chunks download once, in order', async () => {
  const h = harness();
  assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
  assert.deepEqual(h.calls.map(x=>x.path), plan.parts.map(p=>p.path));
});

test('transient network failure retries only the affected part', async () => {
  let failed = false;
  const h = harness({fetchPart(i) {
    if (i === 1 && !failed) { failed = true; throw new TypeError('Failed to fetch'); }
    return new Response(payloads[i]);
  }});
  assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
  assert.deepEqual(h.calls.map(x=>x.path), ['model/part-0','model/part-1','model/part-1','model/part-2']);
  assert.equal(h.calls[2].cache, 'reload');
});

test('truncated and corrupted parts are retried and never accepted', async () => {
  let failures = 0;
  const h = harness({fetchPart(i) {
    if (i === 1 && failures++ === 0) return new Response('tiny');
    if (i === 1 && failures === 2) return new Response('badbad');
    return new Response(payloads[i]);
  }});
  assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
  assert.equal(h.calls.filter(x=>x.path==='model/part-1').length, 3);
});

test('permanent HTTP errors identify part and do not retry', async () => {
  const h = harness({fetchPart:() => new Response('', {status:404})});
  await assert.rejects(h.fetch(signal()), /Part 1\/3: HTTP 404/);
  assert.equal(h.calls.length, 1);
});

test('permanent corruption is bounded and reports verification failure', async () => {
  const h = harness({fetchPart:() => new Response('wrong')});
  await assert.rejects(h.fetch(signal()), /Part 1\/3: Model verification failed/);
  assert.equal(h.calls.length, 3);
});

test('cancellation does not start retries or storage fallback', async () => {
  const controller = new AbortController();
  const h = harness({fetchPart() { controller.abort(); throw new TypeError('Failed to fetch'); }});
  await assert.rejects(h.fetch(controller.signal), /abort/i);
  assert.equal(h.calls.length, 1);
});

function storageMock({failWrite = false, failClose = false} = {}) {
  let writes = [], data = null, aborted = false;
  const file = {
    async createWritable() {
      return {
        async write(blob) {
          if (failWrite && writes.length === 1) throw new Error('QuotaExceededError');
          writes.push(blob);
        },
        async close() {
          if (failClose) throw Error('Close failed');
          data = new File(writes, plan.file);
        },
        async abort() { aborted = true; writes = []; }
      };
    },
    async getFile(){ if (!data) throw Error('No cached file'); return data; }
  };
  const storage = {
    estimate: async () => ({usage:0, quota:2000000}),
    getDirectory: async () => ({getDirectoryHandle:async()=>({getFileHandle:async()=>file})})
  };
  return {storage, aborted:()=>aborted};
}

test('successful streaming writes a cache that is reverified', async () => {
  const {storage, aborted} = storageMock();
  const h = harness({storage});
  assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
  assert.deepEqual(await asBuffer(await h.cached(signal())), expected);
  assert.equal(h.calls.length, 3);
  assert.equal(aborted(), false);
});

for (const stage of ['write','close']) {
  test('OPFS ' + stage + ' failure falls back to verified blobs instead of failing', async () => {
    const {storage, aborted} = storageMock({failWrite:stage==='write',failClose:stage==='close'});
    const h = harness({storage});
    assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
    assert.ok(aborted());
    assert.ok(h.statuses.some(s=>s.includes('Browser storage unavailable')));
    assert.ok(h.calls.slice(-3).every(x=>x.cache==='force-cache'));
  });
}

test('hung requests time out and retry the affected chunk', async () => {
  let failed = false;
  const h = harness({timeoutMs:5, fetchPart(i, options) {
    if (i === 1 && !failed) {
      failed = true;
      return new Promise((resolve, reject) =>
        options.signal.addEventListener('abort', () => reject(options.signal.reason), {once:true}));
    }
    return new Response(payloads[i]);
  }});
  assert.deepEqual(await asBuffer(await h.fetch(signal())), expected);
  assert.equal(h.calls.filter(x=>x.path==='model/part-1').length, 2);
});

test('missing cache or a same-sized corrupt cached model is not trusted', async () => {
  const storage = {getDirectory:async()=>({getDirectoryHandle:async()=>({
    getFileHandle:async()=>({getFile:async()=>new File([Buffer.alloc(plan.size)], plan.file)})
  })})};
  const h = harness({storage});
  assert.equal(await h.cached(signal()), null);
  assert.equal(h.calls.length, 0);
});
