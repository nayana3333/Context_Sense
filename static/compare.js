const compareForm = document.querySelector('#compareForm');
const compareStatement = document.querySelector('#compareStatement');
const compareButton = document.querySelector('#compareButton');
const compareResults = document.querySelector('#compareResults');
const compareError = document.querySelector('#compareError');

const escapeCompareHtml = (value) => String(value).replace(/[&<>'"]/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
}[character]));
const percent = (value) => `${Math.round(Number(value) * 100)}%`;

compareStatement.addEventListener('input', () => {
  document.querySelector('#compareCount').textContent = `${compareStatement.value.length.toLocaleString()} / 5,000`;
});
document.querySelectorAll('[data-compare-example]').forEach((button) => {
  button.addEventListener('click', () => {
    compareStatement.value = button.dataset.compareExample;
    compareStatement.dispatchEvent(new Event('input'));
    compareStatement.focus();
  });
});

function renderComparison(data) {
  const agreement = data.agreement;
  document.querySelector('#consensusTitle').textContent = agreement.unanimous ? `All models selected ${agreement.consensus_label}` : `${agreement.matching_models} of ${agreement.total_models} selected ${agreement.consensus_label}`;
  document.querySelector('#consensusText').textContent = agreement.unanimous ? 'All three models returned the same label.' : 'The models returned different labels.';
  document.querySelector('#consensusCount').textContent = `${agreement.matching_models}/${agreement.total_models}`;
  document.querySelector('#comparisonCards').innerHTML = data.results.map((result) => {
    const alternative = result.top_predictions.find((item) => item.label !== result.label);
    const margin = result.uncertainty?.top_two_margin ?? 0;
    const terms = result.explanation?.top_terms || [];
    return `<article class="comparison-model-card ${result.label === agreement.consensus_label ? 'is-consensus' : ''}">
      <header><div><span>${escapeCompareHtml(result.model)}</span><h3>${escapeCompareHtml(result.label)}</h3></div><strong>${percent(result.confidence)}</strong></header>
      <dl><div><dt>Closest alternative</dt><dd>${alternative ? `${escapeCompareHtml(alternative.label)} · ${percent(alternative.score)}` : 'Not available'}</dd></div><div><dt>Top-two gap</dt><dd>${percent(margin)}</dd></div><div><dt>Confidence band</dt><dd>${escapeCompareHtml(result.uncertainty?.confidence_band || 'Unknown')}</dd></div><div><dt>Latency</dt><dd>${Number(result.latency_ms).toLocaleString()} ms</dd></div></dl>
      <div class="model-score-list">${result.top_predictions.map((item) => `<div><span>${escapeCompareHtml(item.label)}</span><progress max="1" value="${Number(item.score)}" aria-label="${escapeCompareHtml(item.label)} score"></progress><strong>${percent(item.score)}</strong></div>`).join('')}</div>
      <p class="comparison-method">${escapeCompareHtml(result.explanation?.method || 'Explanation unavailable')}</p>
      ${terms.length ? `<div class="tag-list">${terms.map((term) => `<span>${escapeCompareHtml(term.term)}</span>`).join('')}</div>` : ''}
    </article>`;
  }).join('');
  document.querySelector('#compareLatency').textContent = `${Number(data.total_latency_ms).toLocaleString()} ms total runtime`;
  compareResults.hidden = false;
  compareResults.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

compareForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const statement = compareStatement.value.trim();
  compareError.hidden = true;
  compareResults.hidden = true;
  if (!statement) {
    compareError.textContent = 'Enter a statement before comparing models.';
    compareError.hidden = false;
    return;
  }
  compareButton.disabled = true;
  compareButton.classList.add('loading');
  compareButton.querySelector('span').textContent = 'Comparing…';
  try {
    const response = await fetch('/api/v1/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ statement }) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error?.message || `Request failed (${response.status})`);
    renderComparison(data);
  } catch (error) {
    compareError.textContent = error.message;
    compareError.hidden = false;
  } finally {
    compareButton.disabled = false;
    compareButton.classList.remove('loading');
    compareButton.querySelector('span').textContent = 'Compare all models';
  }
});
