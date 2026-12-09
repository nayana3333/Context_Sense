/* Batch mode: classify up to 32 statements and export the results. Depends on common.js (window.CS). */
(() => {
  const { escapeHtml, percent, postJson, getHealth, getMetrics, setBusy, showMessage, hideAll } = window.CS;
  const $ = (selector) => document.querySelector(selector);
  const MAX_ROWS = 32;
  const IDLE_LABEL = 'Run batch';

  const form = $('#batchForm');
  const statements = $('#batchStatements');
  const modelSelect = $('#batchModel');
  const button = $('#batchButton');
  const errorBox = $('#batchError');
  const crisisBox = $('#batchCrisis');
  const results = $('#batchResults');

  let latestBatch = null;
  let latestStatements = [];
  let benchmarks = {};

  const rows = () => statements.value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);

  function updateCount() {
    const count = rows().length;
    const counter = $('#batchCount');
    counter.textContent = `${count} / ${MAX_ROWS} rows`;
    counter.classList.toggle('over-limit', count > MAX_ROWS);
  }
  statements.addEventListener('input', updateCount);
  updateCount();

  function describeModel() {
    const metric = benchmarks[modelSelect.value];
    $('#batchModelHelp').textContent = metric
      ? `Validation: ${metric.accuracy.toFixed(4)} accuracy · ${metric.macro_f1.toFixed(4)} macro-F1.`
      : modelSelect.value === 'contextsense' ? 'Ensemble of all three models; abstains on thin evidence.' : '';
  }
  modelSelect.addEventListener('change', describeModel);

  /** First column of a CSV, honouring quoted cells, escaped quotes and embedded newlines. */
  function firstCsvColumn(source) {
    const text = source.replace(/^﻿/, '');
    const column = [];
    let cell = '';
    let quoted = false;
    let firstCell = true;
    const endRow = () => { if (cell.trim()) column.push(cell.trim()); cell = ''; firstCell = true; };
    for (let index = 0; index < text.length; index += 1) {
      const character = text[index];
      if (quoted) {
        if (character === '"' && text[index + 1] === '"') { if (firstCell) cell += '"'; index += 1; }
        else if (character === '"') quoted = false;
        else if (firstCell) cell += character;
      } else if (character === '"') quoted = true;
      else if (character === ',') { if (firstCell) firstCell = false; }
      else if (character === '\n' || character === '\r') {
        if (character === '\r' && text[index + 1] === '\n') index += 1;
        endRow();
      } else if (firstCell) cell += character;
    }
    endRow();
    if (column.length && ['text', 'statement'].includes(column[0].toLowerCase())) column.shift();
    return column;
  }

  $('#batchFile').addEventListener('change', async (event) => {
    const [file] = event.target.files;
    event.target.value = '';
    hideAll(errorBox);
    if (!file) return;
    if (file.size > 400000) { showMessage(errorBox, 'That file is larger than 400 KB. Import a smaller file.'); return; }
    const source = await file.text();
    const imported = file.name.toLowerCase().endsWith('.csv')
      ? firstCsvColumn(source)
      : source.replace(/^﻿/, '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (!imported.length) { showMessage(errorBox, 'No statements were found in that file.'); return; }
    statements.value = imported.slice(0, MAX_ROWS).join('\n');
    updateCount();
    if (imported.length > MAX_ROWS) showMessage(errorBox, `The file has ${imported.length} rows; only the first ${MAX_ROWS} were imported.`);
  });

  const shownLabel = (result) => result.decision?.presented_label || null;

  function render(data, submitted) {
    latestBatch = data;
    latestStatements = submitted;
    const summary = data.summary;
    const labelled = data.count - summary.abstained;
    $('#batchResultTitle').textContent = `${data.count} statement${data.count === 1 ? '' : 's'} · ${data.model}`;
    $('#batchSummary').innerHTML = [
      ['Labelled', `${labelled} of ${data.count}`],
      ['Needs clarification', summary.abstained],
      ['Average score', summary.average_confidence === null ? '—' : percent(summary.average_confidence)],
      ['Average latency', `${Math.round(summary.average_latency_ms).toLocaleString()} ms`],
    ].map(([label, value]) => `<article><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></article>`).join('');

    const distribution = Object.entries(summary.label_distribution).sort((left, right) => right[1] - left[1]);
    $('#batchDistribution').innerHTML = distribution.length
      ? distribution.map(([label, count]) => `<span><strong>${escapeHtml(label)}</strong>${count}</span>`).join('')
      : '<span class="empty-term">No statement received a label.</span>';

    $('#batchRows').innerHTML = data.results.map((result, index) => {
      const alternative = result.top_predictions.find((item) => item.label !== result.label);
      const shown = shownLabel(result);
      const flagged = result.safety?.high_risk_language;
      return `<tr class="${flagged ? 'row-flagged' : ''}">
        <td>${index + 1}</td>
        <td class="batch-statement" title="${escapeHtml(submitted[index])}">${escapeHtml(submitted[index])}</td>
        <td>${shown ? `<strong>${escapeHtml(shown)}</strong>` : `<span class="muted">Needs clarification</span>`}${flagged ? ' <span class="flag" title="Safety language detected">⚠ safety</span>' : ''}</td>
        <td>${percent(result.confidence)}</td>
        <td>${alternative ? `${escapeHtml(alternative.label)} · ${percent(alternative.score)}` : '—'}</td>
        <td>${escapeHtml(result.uncertainty.confidence_band)}</td>
        <td>${Math.round(result.latency_ms).toLocaleString()} ms</td>
      </tr>`;
    }).join('');
    results.hidden = false;

    if (summary.high_risk_flags) {
      const first = data.results.find((result) => result.safety?.high_risk_language);
      window.CS.showSafety(crisisBox, first.safety, `${summary.high_risk_flags} statement${summary.high_risk_flags === 1 ? '' : 's'} contained language about harm.`);
    }
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const submitted = rows();
    hideAll(errorBox, crisisBox, results);
    if (!submitted.length) { showMessage(errorBox, 'Add at least one statement.'); statements.focus(); return; }
    if (submitted.length > MAX_ROWS) { showMessage(errorBox, `Use no more than ${MAX_ROWS} non-empty rows (you have ${submitted.length}).`); return; }
    setBusy(button, true, IDLE_LABEL, 'Analysing…');
    try {
      const data = await postJson('/api/v1/predict/batch', { statements: submitted, model: modelSelect.value });
      render(data, submitted);
      (data.summary.high_risk_flags ? crisisBox : results).scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (error) {
      showMessage(errorBox, error.message);
    } finally {
      setBusy(button, false, IDLE_LABEL);
      button.disabled = modelSelect.disabled;
    }
  });

  /** Spreadsheet apps execute cells that start with = + - @ ; prefix them so imported text stays text. */
  function csvCell(value) {
    let safe = String(value ?? '');
    if (/^[=+\-@\t\r]/.test(safe)) safe = `'${safe}`;
    return `"${safe.replaceAll('"', '""')}"`;
  }

  $('#downloadBatch').addEventListener('click', () => {
    if (!latestBatch) return;
    const header = ['row', 'statement', 'model', 'label', 'top_guess', 'score', 'alternative', 'alternative_score', 'confidence_band', 'needs_clarification', 'safety_language', 'latency_ms'];
    const body = latestBatch.results.map((result, index) => {
      const alternative = result.top_predictions.find((item) => item.label !== result.label) || {};
      return [
        index + 1, latestStatements[index], result.model, shownLabel(result) ?? '', result.label, result.confidence,
        alternative.label ?? '', alternative.score ?? '', result.uncertainty.confidence_band,
        Boolean(result.uncertainty.abstained), Boolean(result.safety?.high_risk_language), result.latency_ms,
      ];
    });
    const csv = [header, ...body].map((row) => row.map(csvCell).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['﻿', csv], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `contextsense-batch-${latestBatch.model.toLowerCase()}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  });

  (async () => {
    try {
      const [health, metrics] = await Promise.all([getHealth(), getMetrics()]);
      benchmarks = Object.fromEntries(metrics.models.map((metric) => [metric.model.toLowerCase(), metric]));
      const models = window.CS.selectableModels(health);
      const ready = window.CS.fillModelSelect(modelSelect, models, 'bert');
      button.disabled = !ready;
      describeModel();
      if (!ready) showMessage(errorBox, 'No model is available right now.');
    } catch (error) {
      showMessage(errorBox, `Could not load models: ${error.message}`);
    }
  })();
})();
