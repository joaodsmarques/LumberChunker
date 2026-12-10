/* No third-party scripts. User text is always inserted with textContent. */
'use strict';
const $ = id => document.getElementById(id);
let currentId = null, result = null, importedDocument = null, pollTimer = null, selection = 0;
const terminal = new Set(['completed', 'failed', 'cancelled', 'interrupted']);

async function api(path, data) {
  const options = data === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json', 'X-LumberChunker': '1'}, body: JSON.stringify(data)};
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || 'Request failed.');
  return value;
}
function message(text = '') { $('message').textContent = text; $('message').hidden = !text; }
function changeMode() {
  const live = $('provider').value !== 'demo';
  $('live-fields').hidden = !live;
  $('mode-note').textContent = live ? 'Live runs send document windows to this provider and may incur charges. Enter a model ID you have access to.' : 'Demo uses deterministic midpoint boundaries to try the workflow. It does not detect semantic shifts.';
}
$('provider').addEventListener('change', changeMode);
$('text').addEventListener('input', () => { importedDocument = null; $('source-info').textContent = 'Edited text: blank lines define paragraphs. Source characters are preserved in output.'; });
$('threshold').addEventListener('input', () => { $('threshold-value').textContent = `${$('threshold').value} approximate tokens`; });
$('sample').addEventListener('click', async () => {
  try { const value = await api('/api/sample'); $('text').value = value.text; $('title').value = 'Letters at the station'; importedDocument = null; message(); }
  catch (error) { message(error.message); }
});
$('file').addEventListener('change', async () => {
  const file = $('file').files[0]; if (!file) return;
  if (file.size > 10 * 1024 * 1024) { message('Choose a file smaller than 10 MB.'); return; }
  $('start').disabled = true; message('Reading document…');
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = ''; for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    const value = await api('/api/import', {filename: file.name, data: btoa(binary)});
    $('text').value = value.text; $('title').value = file.name; importedDocument = value.document;
    $('source-info').textContent = `${value.paragraphs} paragraphs loaded. Review the text before running. Editing it uses blank lines to re-split paragraphs.`;
    message();
  } catch (error) { message(error.message); }
  finally { $('start').disabled = false; }
});
$('start').addEventListener('click', async () => {
  if (!$('text').value.trim()) { message('Paste a document or load the example first.'); return; }
  const threshold = Number($('threshold').value);
  if (!Number.isInteger(threshold) || threshold < 1 || threshold > 100000) { message('Enter a context target between 1 and 100000.'); return; }
  const provider = $('provider').value;
  if (provider !== 'demo' && !$('model').value.trim()) { message('Enter a model ID for the selected provider.'); return; }
  $('start').disabled = true; message();
  const payload = {title: $('title').value, provider, model: $('model').value.trim(), api_key: $('key').value,
    config: {threshold, temperature: $('omit-temperature').checked ? null : 0.1}};
  if (importedDocument) payload.document = importedDocument; else payload.text = $('text').value;
  try { const job = await api('/api/runs', payload); $('key').value = ''; await selectRun(job.id); await refresh(); }
  catch (error) { message(error.message); }
  finally { $('start').disabled = false; }
});

async function refresh() {
  const jobs = await api('/api/runs'); $('runs').replaceChildren();
  if (!jobs.length) { const p = document.createElement('p'); p.className = 'hint'; p.textContent = 'Your first run will appear here.'; $('runs').append(p); }
  for (const job of jobs) {
    const button = document.createElement('button'); button.className = 'saved';
    const info = document.createElement('div'), title = document.createElement('strong'), meta = document.createElement('small'), badge = document.createElement('span');
    title.textContent = job.title; meta.textContent = `${job.demo ? 'Demo' : job.model} · ${new Date(job.created_at).toLocaleString()}`;
    badge.className = 'badge'; badge.textContent = job.status;
    info.append(title, meta); button.append(info, badge);
    button.addEventListener('click', () => selectRun(job.id).catch(error => message(error.message)));
    $('runs').append(button);
  }
}
async function selectRun(id) {
  selection += 1; const generation = selection;
  if (pollTimer) clearTimeout(pollTimer);
  currentId = id; result = null; $('output').hidden = true; $('empty').hidden = true; $('run-panel').hidden = false;
  $('search').value = ''; message();
  await poll(generation);
}
async function poll(generation) {
  try {
    const job = await api(`/api/runs/${currentId}`);
    if (generation !== selection) return;
    $('run-title').textContent = job.title;
    $('status').textContent = `${job.status} · ${job.processed} / ${job.total} paragraphs · ${job.chunks} chunks`;
    $('progress').max = job.total; $('progress').value = job.processed;
    $('cancel').hidden = terminal.has(job.status) || job.status === 'cancelling';
    $('resume').hidden = !['failed', 'cancelled', 'interrupted'].includes(job.status);
    $('run-error').textContent = job.error || ''; $('run-error').hidden = !job.error;
    $('result-mode').hidden = false; $('result-mode').textContent = job.demo ? 'OFFLINE DEMO' : job.model;
    $('logs').textContent = job.logs.map(e => `${new Date(e.time).toLocaleTimeString()}  ${e.event}  ${e.processed}/${e.total}${e.attempt ? `  attempt ${e.attempt}` : ''}${e.wait ? `  waiting ${e.wait}s` : ''}`).join('\n');
    if (job.status === 'completed') {
      const output = await api(`/api/runs/${currentId}/result`);
      if (generation !== selection) return;
      result = output; renderResult(job); await refresh();
    } else if (!terminal.has(job.status)) {
      pollTimer = setTimeout(() => poll(generation), 600);
    } else { await refresh(); }
  } catch (error) { if (generation === selection) message(`${error.message} Select the saved run or refresh to reconnect.`); }
}
$('cancel').addEventListener('click', async () => {
  try { await api(`/api/runs/${currentId}/cancel`, {}); await selectRun(currentId); }
  catch (error) { message(error.message); }
});
$('resume').addEventListener('click', async () => {
  try { await api(`/api/runs/${currentId}/resume`, {api_key: $('key').value}); $('key').value = ''; await selectRun(currentId); }
  catch (error) { message(`${error.message} For live runs, re-enter a key in the provider settings if the server has none.`); }
});
function renderResult(job) {
  $('output').hidden = false; $('stats').replaceChildren();
  const average = Math.round(result.chunks.reduce((total, chunk) => total + chunk.estimated_tokens, 0) / result.chunks.length);
  for (const [value, label] of [[result.chunks.length, 'chunks'], [result.paragraph_count, 'paragraphs preserved'], [average, 'avg. approximate tokens']]) {
    const item = document.createElement('div'), strong = document.createElement('strong'), span = document.createElement('span');
    item.className = 'stat'; strong.textContent = value; span.textContent = label; item.append(strong, span); $('stats').append(item);
  }
  for (const format of ['json', 'csv', 'txt']) $(''+format).href = `/api/runs/${job.id}/export?format=${format}`;
  $('trace').textContent = result.trace.map(t => `Window [${t.start}, ${t.window_end}) → next chunk starts at paragraph ${t.boundary} (${t.attempts} attempt${t.attempts === 1 ? '' : 's'})`).join('\n') || 'One paragraph; no model decision needed.';
  renderChunks();
}
function renderChunks() {
  if (!result) return;
  $('chunk-list').replaceChildren(); $('chunk-text').textContent = ''; $('chunk-meta').textContent = '';
  const query = $('search').value.toLocaleLowerCase(); let first = null;
  for (const chunk of result.chunks) {
    if (!chunk.text.toLocaleLowerCase().includes(query)) continue;
    const button = document.createElement('button'), title = document.createElement('strong'), meta = document.createElement('span');
    title.textContent = `Chunk ${chunk.id + 1}`; meta.textContent = `${chunk.end_paragraph - chunk.start_paragraph} paragraphs · ≈${chunk.estimated_tokens} tokens`;
    button.append(title, meta); button.addEventListener('click', () => {
      for (const item of $('chunk-list').children) item.classList.remove('selected');
      button.classList.add('selected'); $('chunk-meta').textContent = `PARAGRAPHS ${chunk.start_paragraph}–${chunk.end_paragraph - 1}${chunk.chapters.length ? ' · ' + chunk.chapters.join(' / ') : ''}`;
      $('chunk-text').textContent = chunk.text;
    });
    $('chunk-list').append(button); first ||= button;
  }
  if (first) first.click(); else $('chunk-text').textContent = 'No matching chunks.';
}
$('search').addEventListener('input', renderChunks);
$('refresh').addEventListener('click', () => refresh().catch(error => message(error.message)));
refresh().catch(error => message(error.message));
