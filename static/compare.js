/* Compare mode: the same statement through SVM, LSTM and BERT. Depends on common.js (window.CS). */
(() => {
  const { escapeHtml, percent, postJson, setBusy, showMessage, hideAll, showSafety } = window.CS;
  const $ = (selector) => document.querySelector(selector);

  const form = $('#compareForm');
  const statementInput = $('#compareStatement');
  const button = $('#compareButton');
  const results = $('#compareResults');
  const errorBox = $('#compareError');
  const crisisBox = $('#compareCrisis');
  const IDLE_LABEL = 'Compare all models';

  window.CS.bindCounter(statementInput, $('#compareCount'), 5000);
  window.CS.bindExamples('[data-compare-example]', statementInput);
  window.CS.submitOnShortcut(statementInput, form);

  function modelCard(result, consensusLabel) {
    const abstained = Boolean(result.uncertainty?.abstained);
    const alternative = result.top_predictions.find((item) => item.label !== result.label);
    const terms = result.explanation?.top_terms || [];
    const isConsensus = result.label === consensusLabel;
    const band = result.uncertainty?.confidence_band || 'unknown';
    return `<article class="comparison-model-card ${isConsensus ? 'is-consensus' : ''} ${abstained ? 'is-abstained' : ''}">
      <header>
        <div><span>${escapeHtml(result.model)}</span><h3>${escapeHtml(result.label)}</h3>${abstained ? '<p class="abstain-flag">Low evidence — would abstain</p>' : ''}</div>
        <strong title="Model score, not a calibrated probability">${percent(result.confidence)}</strong>
      </header>
      <dl>
        <div><dt>Closest alternative</dt><dd>${alternative ? `${escapeHtml(alternative.label)} · ${percent(alternative.score)}` : 'Not available'}</dd></div>
        <div><dt>Top-two gap</dt><dd>${percent(result.uncertainty?.top_two_margin ?? 0)}</dd></div>
        <div><dt>Confidence band</dt><dd>${escapeHtml(band.charAt(0).toUpperCase() + band.slice(1))}</dd></div>
        <div><dt>Latency</dt><dd>${Math.round(result.latency_ms).toLocaleString()} ms</dd></div>
      </dl>
      <div class="model-score-list">${result.top_predictions.map((item) => `<div><span>${escapeHtml(item.label)}</span><progress max="1" value="${Number(item.score)}" aria-label="${escapeHtml(item.label)} score"></progress><strong>${percent(item.score)}</strong></div>`).join('')}</div>
      <p class="comparison-method">${escapeHtml(result.explanation?.method || 'Explanation unavailable')}</p>
      ${terms.length ? `<div class="tag-list">${terms.map((term) => `<span class="term ${term.contribution > 0 ? 'term-pos' : 'term-neg'}">${escapeHtml(term.term)}</span>`).join('')}</div>` : ''}
    </article>`;
  }

  function render(data) {
    const agreement = data.agreement;
    const total = agreement.total_models;
    if (total < 2) {
      $('#consensusTitle').textContent = `${agreement.consensus_label} (one model available)`;
      $('#consensusText').textContent = 'Only one model is running on this deployment, so there is nothing to compare against.';
    } else if (agreement.unanimous) {
      $('#consensusTitle').textContent = `All ${total} models chose ${agreement.consensus_label}`;
      $('#consensusText').textContent = 'Every model returned the same label for this statement.';
    } else {
      $('#consensusTitle').textContent = `${agreement.matching_models} of ${total} models chose ${agreement.consensus_label}`;
      $('#consensusText').textContent = 'The models returned different labels. Disagreement is a useful signal that the statement is ambiguous.';
    }
    $('#consensusCount').textContent = `${agreement.matching_models}/${total}`;

    const failures = $('#compareFailures');
    failures.hidden = !(data.failures || []).length;
    failures.innerHTML = (data.failures || []).map((failure) => `<p><strong>${escapeHtml(failure.model)}</strong> was skipped: ${escapeHtml(failure.reason || 'unavailable')}</p>`).join('');

    $('#comparisonCards').innerHTML = data.results.map((result) => modelCard(result, agreement.consensus_label)).join('');
    $('#compareLatency').textContent = `${Math.round(data.total_latency_ms).toLocaleString()} ms total runtime`;
    results.hidden = false;
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const statement = statementInput.value.trim();
    hideAll(errorBox, crisisBox, results);
    if (!statement) {
      showMessage(errorBox, 'Enter a statement before comparing models.');
      statementInput.focus();
      return;
    }
    setBusy(button, true, IDLE_LABEL, 'Comparing…');
    try {
      const data = await postJson('/api/v1/compare', { statement });
      render(data);
      const flagged = showSafety(crisisBox, data.safety);
      (flagged ? crisisBox : results).scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (error) {
      showMessage(errorBox, error.message);
    } finally {
      setBusy(button, false, IDLE_LABEL);
    }
  });
})();
