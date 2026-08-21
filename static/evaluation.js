const evaluationError = document.querySelector('#evaluationError');
const modelSelect = document.querySelector('#evaluationModel');
let evaluationData = null;

const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
}[character]));
const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const decimal = (value) => Number(value).toFixed(4);

function renderComparison(data) {
  const keys = ['accuracy', 'macro_f1', 'weighted_f1', 'cohen_kappa'];
  const best = Object.fromEntries(keys.map((key) => [key, Math.max(...data.models.map((model) => model[key]))]));
  const labels = { accuracy: 'Accuracy', macro_f1: 'Macro-F1', weighted_f1: 'Weighted-F1', cohen_kappa: 'Cohen’s kappa' };
  document.querySelector('#comparisonTable').innerHTML = `<thead><tr><th scope="col">Model</th>${keys.map((key) => `<th scope="col">${labels[key]}</th>`).join('')}<th scope="col">Samples</th></tr></thead><tbody>${data.models.map((model) => `<tr><th scope="row">${escapeHtml(model.model)}</th>${keys.map((key) => `<td class="${model[key] === best[key] ? 'best-value' : ''}">${decimal(model[key])}</td>`).join('')}<td>${model.samples.toLocaleString()}</td></tr>`).join('')}</tbody>`;
}

function renderAgreement(agreement) {
  if (!agreement.available) {
    document.querySelector('#agreementGrid').innerHTML = '';
    document.querySelector('#agreementNote').textContent = agreement.interpretation;
    return;
  }
  const cards = [
    ['All three models', agreement.all_three],
    ['SVM and LSTM', agreement.svm_lstm],
    ['SVM and BERT', agreement.svm_bert],
    ['LSTM and BERT', agreement.lstm_bert],
  ];
  document.querySelector('#agreementGrid').innerHTML = cards.map(([label, value]) => `<article><span>${escapeHtml(label)}</span><strong>${percent(value)}</strong><small>same predicted label</small></article>`).join('');
  document.querySelector('#agreementNote').textContent = agreement.interpretation;
}

function renderAudit(audit) {
  const modelOrder = ['BERT', 'SVM', 'LSTM'];
  document.querySelector('#auditTable').innerHTML = `<thead><tr><th scope="col">Model</th><th scope="col">Accuracy 95% CI</th><th scope="col">Error rate</th><th scope="col">Macro precision</th><th scope="col">Macro recall</th><th scope="col">Largest P–R gap</th></tr></thead><tbody>${modelOrder.map((model) => {
    const stats = audit.model_statistics[model];
    const gap = stats.widest_precision_recall_gap;
    return `<tr><th scope="row">${model}</th><td>${percent(stats.accuracy_ci_95[0])}–${percent(stats.accuracy_ci_95[1])}</td><td>${percent(stats.error_rate)}</td><td>${decimal(stats.macro_precision)}</td><td>${decimal(stats.macro_recall)}</td><td>${escapeHtml(gap.label)} · ${percent(gap.gap)}</td></tr>`;
  }).join('')}</tbody>`;
  document.querySelector('#auditMethod').textContent = audit.method;

  const largest = audit.imbalance.largest_class;
  const smallest = audit.imbalance.smallest_class;
  document.querySelector('#imbalanceSummary').textContent = `${largest.label} is ${audit.imbalance.largest_to_smallest_ratio}× ${smallest.label}`;
  document.querySelector('#classDistribution').innerHTML = audit.class_distribution.map((row) => `<div><span>${escapeHtml(row.label)}</span><progress max="1" value="${row.share}" aria-label="${escapeHtml(row.label)} share"></progress><strong>${percent(row.share)}</strong><small>${row.count.toLocaleString()}</small></div>`).join('');

  document.querySelector('#errorGroups').innerHTML = modelOrder.map((model) => `<article><strong>${model}</strong>${audit.model_statistics[model].top_error_pairs.map((pair) => `<span><i>${escapeHtml(pair.actual)} → ${escapeHtml(pair.predicted)}</i><b>${pair.count.toLocaleString()}</b></span>`).join('')}</article>`).join('');
  document.querySelector('#modelRecommendations').innerHTML = audit.recommendations.map((item) => `<article><span>${escapeHtml(item.use_case)}</span><strong>${escapeHtml(item.model)}</strong><small>${escapeHtml(item.basis)}</small></article>`).join('');
  document.querySelector('#auditLimitations').innerHTML = audit.limitations.map((item) => `<li>${escapeHtml(item)}</li>`).join('');
}

function renderCalibration(calibration) {
  const section = document.querySelector('#calibrationSection');
  if (!calibration) { section.hidden = true; return; }
  section.hidden = false;

  const modelOrder = ['BERT', 'SVM', 'LSTM'].filter((model) => calibration.models[model]);
  document.querySelector('#calibrationTable').innerHTML = `<thead><tr><th scope="col">Model</th><th scope="col">Temperature</th><th scope="col">ECE before</th><th scope="col">ECE after</th><th scope="col">Improvement</th></tr></thead><tbody>${modelOrder.map((model) => {
    const stats = calibration.models[model];
    return `<tr><th scope="row">${model}</th><td>${decimal(stats.temperature)}</td><td>${decimal(stats.ece_before)}</td><td>${decimal(stats.ece_after)}</td><td>${decimal(stats.improvement)}</td></tr>`;
  }).join('')}</tbody>`;
  document.querySelector('#calibrationMethod').textContent = calibration.method;
}

function renderReliability(modelName) {
  const calibration = evaluationData.calibration;
  if (!calibration || !calibration.models[modelName]) {
    document.querySelector('#reliabilityModelLabel').textContent = `${modelName} (not calibrated yet)`;
    document.querySelector('#reliabilityTable').innerHTML = '';
    return;
  }
  document.querySelector('#reliabilityModelLabel').textContent = modelName;
  const bins = calibration.models[modelName].reliability_after.filter((bin) => bin.count > 0);
  document.querySelector('#reliabilityTable').innerHTML = `<thead><tr><th scope="col">Confidence range</th><th scope="col">Samples</th><th scope="col">Avg. confidence</th><th scope="col">Accuracy</th></tr></thead><tbody>${bins.map((bin) => `<tr><td>${percent(bin.bin_low)}–${percent(bin.bin_high)}</td><td>${bin.count.toLocaleString()}</td><td>${percent(bin.avg_confidence)}</td><td>${percent(bin.accuracy)}</td></tr>`).join('')}</tbody>`;
}

function renderDetails(modelName) {
  const details = evaluationData.details[modelName];
  const rows = details.per_class;
  const strongest = [...rows].sort((a, b) => b.f1 - a.f1)[0];
  const weakest = [...rows].sort((a, b) => a.f1 - b.f1)[0];
  let largestConfusion = { count: -1, actual: '', predicted: '' };
  details.confusion_matrix.forEach((row, rowIndex) => row.counts.forEach((count, columnIndex) => {
    if (rowIndex !== columnIndex && count > largestConfusion.count) {
      largestConfusion = { count, actual: row.actual, predicted: evaluationData.labels[columnIndex] };
    }
  }));

  document.querySelector('#insightGrid').innerHTML = `
    <article><span>Strongest class by F1</span><strong>${escapeHtml(strongest.label)}</strong><small>${decimal(strongest.f1)} F1</small></article>
    <article><span>Lowest class by F1</span><strong>${escapeHtml(weakest.label)}</strong><small>${decimal(weakest.f1)} F1</small></article>
    <article><span>Largest confusion</span><strong>${escapeHtml(largestConfusion.actual)} → ${escapeHtml(largestConfusion.predicted)}</strong><small>${largestConfusion.count.toLocaleString()} samples</small></article>`;

  document.querySelector('#classTable').innerHTML = `<thead><tr><th scope="col">Label</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Support</th></tr></thead><tbody>${rows.map((row) => `<tr><th scope="row">${escapeHtml(row.label)}</th><td>${decimal(row.precision)}</td><td>${decimal(row.recall)}</td><td>${decimal(row.f1)}</td><td>${row.support.toLocaleString()}</td></tr>`).join('')}</tbody>`;

  const abbreviations = evaluationData.labels.map((label) => label === 'Personality disorder' ? 'PD' : label.slice(0, 3));
  document.querySelector('#confusionMatrix').innerHTML = `<thead><tr><th scope="col">Actual \ Predicted</th>${evaluationData.labels.map((label, index) => `<th scope="col"><abbr title="${escapeHtml(label)}">${escapeHtml(abbreviations[index])}</abbr></th>`).join('')}</tr></thead><tbody>${details.confusion_matrix.map((row) => {
    const maximum = Math.max(...row.counts);
    return `<tr><th scope="row">${escapeHtml(row.actual)}</th>${row.counts.map((count) => {
      const level = maximum ? Math.min(5, Math.ceil((count / maximum) * 5)) : 0;
      return `<td class="heat-${level}">${count.toLocaleString()}</td>`;
    }).join('')}</tr>`;
  }).join('')}</tbody>`;
}

async function initializeEvaluation() {
  try {
    const response = await fetch('/api/v1/evaluation');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || 'Evaluation data is unavailable.');
    evaluationData = data;
    const sampleCounts = [...new Set(data.models.map((model) => model.samples))];
    document.querySelector('#labSamples').textContent = sampleCounts.length === 1
      ? `${sampleCounts[0].toLocaleString()} per model`
      : `${Math.min(...sampleCounts).toLocaleString()}–${Math.max(...sampleCounts).toLocaleString()} (varies by model)`;
    renderComparison(data);
    renderAudit(data.audit);
    renderAgreement(data.agreement);
    renderCalibration(data.calibration);
    renderDetails(modelSelect.value);
    renderReliability(modelSelect.value);
  } catch (error) {
    evaluationError.textContent = error.message;
    evaluationError.hidden = false;
  }
}

modelSelect.addEventListener('change', () => { renderDetails(modelSelect.value); renderReliability(modelSelect.value); });
initializeEvaluation();
