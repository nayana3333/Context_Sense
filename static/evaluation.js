/* Evaluation page. Everything shown here comes from /api/v1/evaluation. Depends on common.js (window.CS). */
(() => {
  const { escapeHtml, percent, decimal, requestJson, showMessage } = window.CS;
  const $ = (selector) => document.querySelector(selector);
  const modelSelect = $('#evaluationModel');
  const MODEL_ORDER = ['BERT', 'SVM', 'LSTM'];
  let evaluationData = null;

  const pct1 = (value) => percent(value, 1);

  /** Replace a table's rows while keeping its visually hidden <caption>. */
  function fillTable(selector, markup) {
    const table = $(selector);
    const caption = table.querySelector('caption')?.outerHTML ?? '';
    table.innerHTML = caption + markup;
  }

  const headRow = (labels, leftColumns = []) => `<thead><tr>${labels.map((label, index) => `<th scope="col"${leftColumns.includes(index) ? ' class="left"' : ''}>${escapeHtml(label)}</th>`).join('')}</tr></thead>`;

  function renderFacts(data) {
    const counts = data.models.map((model) => model.samples);
    const [low, high] = [Math.min(...counts), Math.max(...counts)];
    $('#labSamples').textContent = low === high ? `${low.toLocaleString()} per model` : `${low.toLocaleString()}–${high.toLocaleString()}`;
    $('#labModels').textContent = String(data.models.length);
  }

  function renderComparison(data) {
    const keys = ['accuracy', 'macro_f1', 'weighted_f1', 'cohen_kappa'];
    const titles = { accuracy: 'Accuracy', macro_f1: 'Macro-F1', weighted_f1: 'Weighted-F1', cohen_kappa: 'Cohen’s kappa' };
    const best = Object.fromEntries(keys.map((key) => [key, Math.max(...data.models.map((model) => model[key]))]));
    const body = data.models.map((model) => `<tr><th scope="row">${escapeHtml(model.model)}</th>${keys.map((key) => `<td class="${model[key] === best[key] ? 'best-value' : ''}">${decimal(model[key])}</td>`).join('')}<td>${model.samples.toLocaleString()}</td><td class="left">${escapeHtml(model.split?.description || '—')}</td></tr>`).join('');
    fillTable('#comparisonTable', `${headRow(['Model', ...keys.map((key) => titles[key]), 'Samples', 'Validation split'], [6])}<tbody>${body}</tbody>`);
  }

  function renderAgreement(agreement) {
    if (!agreement.available) {
      fillTable('#headToHeadTable', '');
      $('#agreementGrid').innerHTML = '';
      $('#agreementNote').textContent = 'Agreement needs prediction files from all three models. Run evaluate.py after training each model.';
      return;
    }
    const best = Math.max(...Object.values(agreement.head_to_head).map((row) => row.macro_f1));
    const body = MODEL_ORDER.filter((model) => agreement.head_to_head[model]).map((model) => {
      const row = agreement.head_to_head[model];
      return `<tr><th scope="row">${model}</th><td>${decimal(row.accuracy)}</td><td class="${row.macro_f1 === best ? 'best-value' : ''}">${decimal(row.macro_f1)}</td><td>${agreement.samples.toLocaleString()}</td></tr>`;
    }).join('');
    fillTable('#headToHeadTable', `${headRow(['Model', 'Accuracy', 'Macro-F1', 'Shared rows'])}<tbody>${body}</tbody>`);

    const cards = [['All three models', agreement.all_three], ['SVM and LSTM', agreement.svm_lstm], ['SVM and BERT', agreement.svm_bert], ['LSTM and BERT', agreement.lstm_bert]];
    $('#agreementGrid').innerHTML = cards.map(([label, value]) => `<article><span>${escapeHtml(label)}</span><strong>${pct1(value)}</strong><small>same predicted label</small></article>`).join('');
    $('#agreementNote').textContent = `${agreement.interpretation} ${agreement.basis}`;
  }

  function renderAudit(audit) {
    const body = MODEL_ORDER.map((model) => {
      const stats = audit.model_statistics[model];
      const gap = stats.widest_precision_recall_gap;
      return `<tr><th scope="row">${model}</th><td>${pct1(stats.accuracy_ci_95[0])}–${pct1(stats.accuracy_ci_95[1])}</td><td>${pct1(stats.error_rate)}</td><td>${decimal(stats.macro_precision)}</td><td>${decimal(stats.macro_recall)}</td><td class="left">${escapeHtml(gap.label)} · ${pct1(gap.gap)}</td></tr>`;
    }).join('');
    fillTable('#auditTable', `${headRow(['Model', 'Accuracy 95% CI', 'Error rate', 'Macro precision', 'Macro recall', 'Largest precision–recall gap'], [5])}<tbody>${body}</tbody>`);
    $('#auditMethod').textContent = audit.method;

    const { largest_class: largest, smallest_class: smallest, largest_to_smallest_ratio: ratio } = audit.imbalance;
    $('#imbalanceSummary').textContent = `${largest.label} is ${ratio}× ${smallest.label}`;
    $('#classDistribution').innerHTML = audit.class_distribution.map((row) => `<div><span>${escapeHtml(row.label)}</span><progress max="1" value="${row.share}" aria-label="${escapeHtml(row.label)} share"></progress><strong>${pct1(row.share)}</strong><small>${row.count.toLocaleString()}</small></div>`).join('');

    $('#errorGroups').innerHTML = MODEL_ORDER.map((model) => `<article><strong>${model}</strong>${audit.model_statistics[model].top_error_pairs.map((pair) => `<span><i>${escapeHtml(pair.actual)} → ${escapeHtml(pair.predicted)}</i><b>${pair.count.toLocaleString()}</b></span>`).join('')}</article>`).join('');
    $('#modelRecommendations').innerHTML = audit.recommendations.map((item) => `<article><span>${escapeHtml(item.use_case)}</span><strong>${escapeHtml(item.model)}</strong><small>${escapeHtml(item.basis)}</small></article>`).join('');
    $('#auditLimitations').innerHTML = audit.limitations.map((item) => `<li>${escapeHtml(item)}</li>`).join('');
  }

  function renderCalibration(calibration) {
    const section = $('#calibrationSection');
    const available = calibration && MODEL_ORDER.filter((model) => calibration.models[model]);
    section.hidden = !available?.length;
    if (section.hidden) return;
    const body = available.map((model) => {
      const stats = calibration.models[model];
      return `<tr><th scope="row">${model}</th><td>${decimal(stats.temperature, 2)}</td><td>${decimal(stats.ece_before)}</td><td class="best-value">${decimal(stats.ece_after)}</td><td>${decimal(stats.improvement)}</td><td>${(stats.samples_reported ?? 0).toLocaleString()}</td></tr>`;
    }).join('');
    fillTable('#calibrationTable', `${headRow(['Model', 'Temperature', 'ECE before', 'ECE after', 'Improvement', 'Held-out rows'])}<tbody>${body}</tbody>`);
    $('#calibrationMethod').textContent = `${calibration.method} Lower ECE is better.`;
  }

  function renderReliability(modelName) {
    const stats = evaluationData.calibration?.models?.[modelName];
    $('#reliabilityModelLabel').textContent = stats ? modelName : `${modelName} (not calibrated)`;
    if (!stats) { fillTable('#reliabilityTable', ''); return; }
    const bins = stats.reliability_after.filter((bin) => bin.count > 0);
    const body = bins.map((bin) => {
      const gap = Math.abs(bin.avg_confidence - bin.accuracy);
      return `<tr><td class="left">${pct1(bin.bin_low)}–${pct1(bin.bin_high)}</td><td>${bin.count.toLocaleString()}</td><td>${pct1(bin.avg_confidence)}</td><td>${pct1(bin.accuracy)}</td><td class="${gap > 0.1 ? 'gap-wide' : ''}">${pct1(gap)}</td></tr>`;
    }).join('');
    fillTable('#reliabilityTable', `${headRow(['Confidence range', 'Samples', 'Avg. confidence', 'Accuracy', 'Gap'], [0])}<tbody>${body}</tbody>`);
  }

  function renderDetails(modelName) {
    const details = evaluationData.details[modelName];
    const rows = details.per_class;
    const strongest = [...rows].sort((a, b) => b.f1 - a.f1)[0];
    const weakest = [...rows].sort((a, b) => a.f1 - b.f1)[0];
    let largest = { count: -1, actual: '', predicted: '' };
    details.confusion_matrix.forEach((row, rowIndex) => row.counts.forEach((count, columnIndex) => {
      if (rowIndex !== columnIndex && count > largest.count) largest = { count, actual: row.actual, predicted: evaluationData.labels[columnIndex] };
    }));

    $('#insightGrid').innerHTML = `
      <article><span>Strongest class by F1</span><strong>${escapeHtml(strongest.label)}</strong><small>${decimal(strongest.f1)} F1</small></article>
      <article><span>Lowest class by F1</span><strong>${escapeHtml(weakest.label)}</strong><small>${decimal(weakest.f1)} F1</small></article>
      <article><span>Largest confusion</span><strong>${escapeHtml(largest.actual)} → ${escapeHtml(largest.predicted)}</strong><small>${largest.count.toLocaleString()} samples</small></article>`;

    fillTable('#classTable', `${headRow(['Label', 'Precision', 'Recall', 'F1', 'Support'])}<tbody>${rows.map((row) => `<tr><th scope="row">${escapeHtml(row.label)}</th><td>${decimal(row.precision)}</td><td>${decimal(row.recall)}</td><td>${decimal(row.f1)}</td><td>${row.support.toLocaleString()}</td></tr>`).join('')}</tbody>`);

    const short = evaluationData.labels.map((label) => (label === 'Personality disorder' ? 'PD' : label.slice(0, 3)));
    const columns = evaluationData.labels.map((label, index) => `<th scope="col"><abbr title="${escapeHtml(label)}">${escapeHtml(short[index])}</abbr></th>`).join('');
    const body = details.confusion_matrix.map((row) => {
      const maximum = Math.max(...row.counts);
      return `<tr><th scope="row">${escapeHtml(row.actual)}</th>${row.counts.map((count) => {
        const level = maximum ? Math.min(5, Math.ceil((count / maximum) * 5)) : 0;
        return `<td class="heat-${level}">${count.toLocaleString()}</td>`;
      }).join('')}</tr>`;
    }).join('');
    fillTable('#confusionMatrix', `<thead><tr><th scope="col">Actual ↓ / Predicted →</th>${columns}</tr></thead><tbody>${body}</tbody>`);
  }

  async function initialize() {
    try {
      const data = await requestJson('/api/v1/evaluation');
      evaluationData = data;
      renderFacts(data);
      renderComparison(data);
      renderAgreement(data.agreement);
      renderAudit(data.audit);
      renderCalibration(data.calibration);
      renderDetails(modelSelect.value);
      renderReliability(modelSelect.value);
    } catch (error) {
      showMessage($('#evaluationError'), error.message || 'Evaluation data is unavailable.');
    }
  }

  modelSelect.addEventListener('change', () => {
    if (!evaluationData) return;
    renderDetails(modelSelect.value);
    renderReliability(modelSelect.value);
  });
  initialize();
})();
