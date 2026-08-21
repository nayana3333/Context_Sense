const batchForm = document.querySelector('#batchForm');
const batchStatements = document.querySelector('#batchStatements');
const batchModel = document.querySelector('#batchModel');
const batchButton = document.querySelector('#batchButton');
const batchError = document.querySelector('#batchError');
const batchResults = document.querySelector('#batchResults');
let latestBatch = null;
let latestStatements = [];

const escapeBatchHtml = (value) => String(value).replace(/[&<>'"]/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
}[character]));
const asPercent = (value) => `${Math.round(Number(value) * 100)}%`;
const lines = () => batchStatements.value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);

function updateBatchCount() {
  const count = lines().length;
  const counter = document.querySelector('#batchCount');
  counter.textContent = `${count} / 32 rows`;
  counter.classList.toggle('over-limit', count > 32);
}

batchStatements.addEventListener('input', updateBatchCount);
batchModel.addEventListener('change', () => {
  const notes = {
    bert: 'BERT: 0.8360 accuracy · 0.8106 macro-F1.',
    svm: 'SVM: 0.7699 accuracy · 0.7306 macro-F1.',
    lstm: 'LSTM: 0.7548 accuracy · 0.7057 macro-F1.',
  };
  document.querySelector('#batchModelHelp').textContent = notes[batchModel.value];
});

function parseFirstCsvColumn(source) {
  const rows = [];
  let cell = '';
  let quoted = false;
  for (let index = 0; index < source.length; index += 1) {
    const character = source[index];
    if (character === '"' && quoted && source[index + 1] === '"') { cell += '"'; index += 1; }
    else if (character === '"') quoted = !quoted;
    else if ((character === ',' || character === '\n' || character === '\r') && !quoted) {
      if (character === ',') {
        if (cell.trim()) rows.push(cell.trim());
        cell = '';
        while (index < source.length && source[index] !== '\n' && source[index] !== '\r') index += 1;
        if (source[index] === '\r' && source[index + 1] === '\n') index += 1;
      } else {
        if (cell.trim()) rows.push(cell.trim());
        cell = '';
        if (character === '\r' && source[index + 1] === '\n') index += 1;
      }
    } else cell += character;
  }
  if (cell.trim()) rows.push(cell.trim());
  if (rows.length && ['text', 'statement'].includes(rows[0].toLowerCase())) rows.shift();
  return rows;
}

document.querySelector('#batchFile').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const source = await file.text();
  const imported = file.name.toLowerCase().endsWith('.csv')
    ? parseFirstCsvColumn(source)
    : source.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
  batchStatements.value = imported.slice(0, 32).join('\n');
  updateBatchCount();
  if (imported.length > 32) {
    batchError.textContent = `Imported ${imported.length} rows; only the first 32 were added.`;
    batchError.hidden = false;
  }
});

function renderBatch(data, statements) {
  latestBatch = data;
  latestStatements = statements;
  document.querySelector('#batchResultTitle').textContent = `${data.count} statements · ${data.model}`;
  const summary = data.summary;
  document.querySelector('#batchSummary').innerHTML = [
    ['Rows analysed', data.count],
    ['Average score', asPercent(summary.average_confidence)],
    ['Needs clarification', summary.abstained],
    ['Average latency', `${Number(summary.average_latency_ms).toLocaleString()} ms`],
  ].map(([label, value]) => `<article><span>${escapeBatchHtml(label)}</span><strong>${escapeBatchHtml(value)}</strong></article>`).join('');
  document.querySelector('#batchDistribution').innerHTML = Object.entries(summary.label_distribution)
    .sort((left, right) => right[1] - left[1])
    .map(([label, count]) => `<span><strong>${escapeBatchHtml(label)}</strong>${count}</span>`).join('');
  document.querySelector('#batchRows').innerHTML = data.results.map((result, index) => {
    const alternative = result.top_predictions.find((item) => item.label !== result.label);
    const shownLabel = result.decision?.presented_label || 'Needs clarification';
    return `<tr><td>${index + 1}</td><td class="batch-statement" title="${escapeBatchHtml(statements[index])}">${escapeBatchHtml(statements[index])}</td><td><strong>${escapeBatchHtml(shownLabel)}</strong></td><td>${asPercent(result.confidence)}</td><td>${alternative ? `${escapeBatchHtml(alternative.label)} · ${asPercent(alternative.score)}` : '—'}</td><td>${escapeBatchHtml(result.uncertainty.confidence_band)}</td><td>${Number(result.latency_ms).toLocaleString()} ms</td></tr>`;
  }).join('');
  batchResults.hidden = false;
  batchResults.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

batchForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const statements = lines();
  batchError.hidden = true;
  batchResults.hidden = true;
  if (!statements.length || statements.length > 32) {
    batchError.textContent = statements.length ? 'Use no more than 32 non-empty rows.' : 'Add at least one statement.';
    batchError.hidden = false;
    return;
  }
  batchButton.disabled = true;
  batchButton.classList.add('loading');
  batchButton.querySelector('span').textContent = 'Analysing…';
  try {
    const response = await fetch('/api/v1/predict/batch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ statements, model: batchModel.value }) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error?.message || `Request failed (${response.status})`);
    renderBatch(data, statements);
  } catch (error) {
    batchError.textContent = error.message;
    batchError.hidden = false;
  } finally {
    batchButton.disabled = false;
    batchButton.classList.remove('loading');
    batchButton.querySelector('span').textContent = 'Run batch';
  }
});

function csvCell(value) {
  let safe = String(value ?? '');
  if (/^[=+\-@]/.test(safe)) safe = `'${safe}`;
  return `"${safe.replaceAll('"', '""')}"`;
}

document.querySelector('#downloadBatch').addEventListener('click', () => {
  if (!latestBatch) return;
  const header = ['row', 'statement', 'model', 'label', 'score', 'alternative', 'alternative_score', 'confidence_band', 'abstained', 'latency_ms'];
  const rows = latestBatch.results.map((result, index) => {
    const alternative = result.top_predictions.find((item) => item.label !== result.label) || {};
    return [index + 1, latestStatements[index], result.model, result.label, result.confidence, alternative.label, alternative.score, result.uncertainty.confidence_band, result.uncertainty.abstained, result.latency_ms];
  });
  const csv = [header, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `contextsense-batch-${batchModel.value}.csv`;
  link.click();
  URL.revokeObjectURL(url);
});

fetch('/api/v1/health').then((response) => response.json()).then((health) => {
  const available = Object.fromEntries(health.models.map((model) => [model.id, model.available]));
  [...batchModel.options].forEach((option) => { option.disabled = !available[option.value]; });
  if (!available.bert) batchModel.value = available.svm ? 'svm' : 'lstm';
});
