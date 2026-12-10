/* Exercise browser event handlers without installing a DOM or contacting a server. */
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const test = require('node:test');
const vm = require('node:vm');

class Element {
  constructor() { this.children = []; this.listeners = {}; this.value = ''; this.hidden = false; this.checked = false; this.textContent = ''; this.classes = new Set(); this.files = []; }
  get classList() { return {add: name => this.classes.add(name), remove: name => this.classes.delete(name)}; }
  addEventListener(event, callback) { (this.listeners[event] ||= []).push(callback); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  async fire(event) { for (const callback of this.listeners[event] || []) await callback({target: this}); }
  click() { return this.fire('click'); }
}
const flush = () => new Promise(resolve => setImmediate(resolve));
const chunk = (id, text) => ({id, text, start_paragraph: id, end_paragraph: id + 1, estimated_tokens: 8, chapters: []});
const job = id => ({id, title: '<script>untrusted title</script>', status: 'completed', processed: 2, total: 2, chunks: 2, demo: true, model: 'offline-midpoint-v1', logs: [], created_at: '2026-01-01T00:00:00Z'});
const output = text => ({paragraph_count: 2, chunks: [chunk(0, text), chunk(1, 'Second passage')], trace: []});

async function setup(handler) {
  const html = readFileSync('lumberchunker/static/index.html', 'utf8');
  const elements = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element()]));
  elements.provider.value = 'demo'; elements.threshold.value = '550'; elements.title.value = 'Test';
  const requests = [];
  const context = vm.createContext({document: {getElementById: id => { assert.ok(elements[id], `Unknown DOM ID ${id}`); return elements[id]; }, createElement: () => new Element()},
    fetch: async (path, options = {}) => {
      requests.push({path, options});
      const result = await handler(path, options);
      return {ok: result.status === undefined || result.status < 400, json: async () => result.body};
    }, setTimeout, clearTimeout, Uint8Array, btoa: value => Buffer.from(value, 'binary').toString('base64')});
  vm.runInContext(readFileSync('lumberchunker/static/app.js', 'utf8'), context);
  await flush();
  return {elements, requests};
}

test('sample → offline run → safe chunk text, search and download links', async () => {
  const id = 'a'.repeat(32);
  const unsafeText = '<img src=x onerror=alert(1)> A passage';
  const {elements: e, requests} = await setup(async (path, options) => {
    if (path === '/api/sample') return {body: {text: 'First\n\nSecond'}};
    if (path === '/api/runs' && options.method === 'POST') return {body: job(id)};
    if (path === '/api/runs') return {body: []};
    if (path.endsWith('/result')) return {body: output(unsafeText)};
    return {body: job(id)};
  });
  await e.sample.click();
  assert.equal(e.text.value, 'First\n\nSecond');
  e.key.value = 'temporary-test-secret';
  await e.start.click();
  assert.equal(e.key.value, '');
  assert.equal(e['run-title'].textContent, '<script>untrusted title</script>');
  assert.equal(e['chunk-text'].textContent, unsafeText);
  assert.equal(e.output.hidden, false);
  assert.equal(e['result-mode'].textContent, 'OFFLINE DEMO');
  assert.equal(e.json.href, `/api/runs/${id}/export?format=json`);
  const created = requests.find(r => r.options.method === 'POST');
  assert.equal(created.options.headers['X-LumberChunker'], '1');
  assert.equal(JSON.parse(created.options.body).provider, 'demo');
  e.search.value = 'second'; await e.search.fire('input');
  assert.equal(e['chunk-list'].children.length, 1);
  assert.equal(e['chunk-text'].textContent, 'Second passage');
  e.search.value = 'missing'; await e.search.fire('input');
  assert.equal(e['chunk-text'].textContent, 'No matching chunks.');
});

test('model settings and invalid form values prevent unintended requests', async () => {
  const {elements: e, requests} = await setup(async () => ({body: []}));
  await e.start.click(); assert.match(e.message.textContent, /Paste a document/);
  e.text.value = 'paragraph'; e.provider.value = 'openai'; await e.provider.fire('change');
  assert.equal(e['live-fields'].hidden, false);
  await e.start.click(); assert.match(e.message.textContent, /model ID/);
  e.threshold.value = '-1'; await e.start.click(); assert.match(e.message.textContent, /context target/);
  assert.equal(requests.filter(r => r.options.method === 'POST').length, 0);
});

test('upload preserves explicit paragraphs and editing switches to text input', async () => {
  const document = {text: 'One\n\nparagraph\n\nTwo', paragraphs: [{start: 0, end: 14, chapter: 'I'}, {start: 16, end: 19, chapter: 'II'}]};
  const id = 'b'.repeat(32);
  const {elements: e, requests} = await setup(async (path, options) => {
    if (path === '/api/import') return {body: {document, text: document.text, paragraphs: 2}};
    if (path === '/api/runs') return {body: options.method === 'POST' ? job(id) : []};
    if (path.endsWith('/result')) return {body: output('One')};
    return {body: job(id)};
  });
  e.file.files = [{name: 'source.json', size: 2, arrayBuffer: async () => Uint8Array.from([91, 93]).buffer}];
  await e.file.fire('change'); await e.start.click();
  assert.deepEqual(JSON.parse(requests.find(r => r.path === '/api/runs' && r.options.method === 'POST').options.body).document, document);
  await e.text.fire('input'); await e.start.click();
  const last = requests.filter(r => r.path === '/api/runs' && r.options.method === 'POST').at(-1);
  assert.equal(JSON.parse(last.options.body).document, undefined);
  assert.equal(JSON.parse(last.options.body).text, e.text.value);
});

test('late response for an older run cannot overwrite a newly selected run', async () => {
  const a = 'a'.repeat(32), b = 'b'.repeat(32);
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const {elements: e} = await setup(async path => {
    if (path === '/api/runs') return {body: [job(a), job(b)]};
    if (path === `/api/runs/${a}/result`) { await gate; return {body: output('Old result')}; }
    if (path === `/api/runs/${b}/result`) return {body: output('New result')};
    return {body: job(path.includes(a) ? a : b)};
  });
  const old = e.runs.children[0].click(); await flush();
  await e.runs.children[1].click();
  assert.equal(e['chunk-text'].textContent, 'New result');
  release(); await old;
  assert.equal(e['chunk-text'].textContent, 'New result');
});
