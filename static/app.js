/* Single-statement workspace. Depends on common.js (window.CS). */
(() => {
  const { escapeHtml, percent, humanize, postJson, getHealth, getMetrics, setBusy, showMessage, hideAll } = window.CS;

  const $ = (selector) => document.querySelector(selector);
  const form = $('#predictionForm');
  const statementInput = $('#statement');
  const modelSelect = $('#model');
  const predictBtn = $('#predictBtn');
  const resultCard = $('#resultCard');
  const errorCard = $('#errorCard');
  const crisisCard = $('#crisisCard');
  const clarificationCard = $('#clarificationCard');
  const assistantToggle = $('#useAssistant');
  const IDLE_LABEL = 'Analyse text';

  let sessionId = null;
  let latestRequestId = null;

  const updateCounter = window.CS.bindCounter(statementInput, $('#characterCount'), 5000);
  window.CS.bindExamples('[data-example]', statementInput);
  window.CS.submitOnShortcut(statementInput, form);

  const bars = (rows) => rows.map((item) => `<div>
      <span>${escapeHtml(item.label)}</span>
      <progress max="1" value="${Number(item.score)}" aria-label="${escapeHtml(item.label)} score"></progress>
      <strong>${percent(item.score)}</strong>
    </div>`).join('');

  const chip = (text, className = '') => `<span class="${className}">${escapeHtml(text)}</span>`;

  function resetOutput() {
    hideAll(errorCard, crisisCard, clarificationCard, resultCard, $('#assistantPanel'));
  }

  function renderBenchmarks(metrics, health) {
    const runtime = Object.fromEntries(health.models.map((model) => [model.name, model]));
    $('#metricsGrid').innerHTML = metrics.models.map((metric, index) => {
      const state = runtime[metric.model];
      const label = state?.enabled === false ? 'benchmark only' : state?.available ? 'runtime ready' : 'unavailable';
      return `<article class="metric ${index === 0 ? 'metric-best' : ''}">
        <div class="metric-title"><strong>${escapeHtml(metric.model)}</strong><span class="runtime ${state?.available ? 'ready' : ''}">${label}</span></div>
        <div class="primary-score"><span>${metric.macro_f1.toFixed(4)}</span><small>macro-F1</small></div>
        <dl><div><dt>Accuracy</dt><dd>${metric.accuracy.toFixed(4)}</dd></div><div><dt>Kappa</dt><dd>${metric.cohen_kappa.toFixed(4)}</dd></div><div><dt>Samples</dt><dd>${metric.samples.toLocaleString()}</dd></div></dl>
      </article>`;
    }).join('');
  }

  async function initialize() {
    try {
      const [health, metrics] = await Promise.all([getHealth(), getMetrics()]);
      const models = window.CS.selectableModels(health);
      const ready = window.CS.fillModelSelect(modelSelect, models, 'contextsense');
      predictBtn.disabled = !ready;
      if (!ready) showMessage(errorCard, 'No model is available right now. Check the API health page for details.');
      renderBenchmarks(metrics, health);

      if (health.assistant?.configured) {
        $('#assistantConsent').hidden = false;
        $('#assistantHelp').textContent = `Opt in to send this statement to ${health.assistant.provider} for a short written reply. ${health.assistant.data_notice || ''}`.trim();
      }
    } catch (error) {
      showMessage(errorCard, `Could not load service details: ${error.message}`);
    }
    // Conversation memory is optional: a failure must never block classification.
    try {
      sessionId = (await postJson('/api/v1/conversations', {})).session_id;
    } catch {
      sessionId = null;
    }
  }

  function renderUnderstanding(data) {
    const understanding = data.understanding || {};
    const meta = [
      chip(understanding.language?.name || 'Unknown language'),
      understanding.intent ? chip(humanize(understanding.intent)) : '',
      chip(`${data.uncertainty?.confidence_band || 'unknown'} confidence`),
    ];
    if (understanding.negation?.detected) meta.push(chip(`negation: ${understanding.negation.cues.join(', ')}`, 'chip-warn'));
    if (understanding.normalization?.applied) meta.push(chip('Hinglish normalised', 'chip-note'));
    $('#understandingMeta').innerHTML = meta.join('');

    const themes = understanding.themes || [];
    $('#themeList').innerHTML = themes.length
      ? themes.map((item) => chip(humanize(item.theme))).join('')
      : chip('No strong theme found', 'empty-term');
    $('#uncertaintyNote').textContent = data.uncertainty?.message || '';

    if (understanding.clarification?.needed && understanding.clarification.question) {
      clarificationCard.innerHTML = `<strong>Clarification suggested</strong><p>${escapeHtml(understanding.clarification.question)}</p>`;
      clarificationCard.hidden = false;
    }
  }

  function renderAssistant(data) {
    const panel = $('#assistantPanel');
    const assistant = data.assistant || {};
    if (['available', 'safety_fallback'].includes(assistant.status)) {
      $('#assistantModel').textContent = assistant.model;
      $('#assistantSummary').textContent = assistant.summary;
      $('#assistantResponse').textContent = assistant.supportive_response;
      $('#assistantSteps').innerHTML = (assistant.suggested_next_steps || []).map((step) => `<li>${escapeHtml(step)}</li>`).join('');
      $('#assistantDisclaimer').textContent = assistant.disclaimer;
      panel.hidden = false;
    } else if (assistant.status === 'unavailable') {
      $('#assistantModel').textContent = 'Fallback';
      $('#assistantSummary').textContent = assistant.message;
      $('#assistantResponse').textContent = assistant.fallback;
      $('#assistantSteps').innerHTML = '';
      $('#assistantDisclaimer').textContent = '';
      panel.hidden = false;
    }
  }

  function renderExplanation(data) {
    const explanation = data.explanation || {};
    $('#explanationMethod').textContent = explanation.method || '';
    const terms = explanation.top_terms || [];
    $('#termList').innerHTML = terms.length
      ? terms.map((item) => {
        const sign = item.contribution > 0 ? 'term-pos' : 'term-neg';
        const sources = item.models ? ` title="Seen by ${escapeHtml(item.models.join(', '))}"` : '';
        return `<span class="term ${sign}"${sources}>${escapeHtml(item.term)} <small>${item.contribution > 0 ? '+' : ''}${item.contribution}</small></span>`;
      }).join('')
      : chip('No word-level explanation for this input.', 'empty-term');

    const byModel = $('#byModel');
    const entries = Object.entries(explanation.by_model || {});
    byModel.hidden = entries.length === 0;
    $('#byModelList').innerHTML = entries.map(([name, list]) => `<div><strong>${escapeHtml(name)}</strong><div class="tag-list">${
      list.length ? list.map((item) => `<span class="term ${item.contribution > 0 ? 'term-pos' : 'term-neg'}">${escapeHtml(item.term)} <small>${item.contribution > 0 ? '+' : ''}${item.contribution}</small></span>`).join('') : chip('—', 'empty-term')
    }</div></div>`).join('');
  }

  function renderPolicy(data) {
    const policy = data.decision_policy;
    $('#policyPanel').hidden = !policy;
    if (!policy) return;
    const unavailable = (policy.unavailable_models || []).length ? ` · unavailable: ${policy.unavailable_models.join(', ')}` : '';
    const override = policy.transparent_override ? ` · short-text correction applied (${(policy.matched_cues || []).join(', ')})` : '';
    const policyName = humanize(policy.name);
    $('#policyName').textContent = `${policyName.charAt(0).toUpperCase()}${policyName.slice(1)}${override}${unavailable}`;
    $('#constituentList').innerHTML = policy.constituent_predictions
      .map((item) => `<span><strong>${escapeHtml(item.model)}</strong> ${escapeHtml(item.label)} · ${percent(item.score)}</span>`)
      .join('');
  }

  function renderResult(data) {
    latestRequestId = data.request_id;
    const abstained = Boolean(data.uncertainty?.abstained) || !data.decision?.presented_label;
    const shown = data.decision?.presented_label;

    resultCard.classList.toggle('is-abstained', abstained);
    $('#resultEyebrow').textContent = abstained ? 'No label shown' : 'Model output';
    $('#resultLabel').textContent = abstained ? 'Needs clarification' : shown;
    $('#confidenceNote').textContent = abstained
      ? `The closest guess was “${data.label}”, but the evidence is too thin to show it as a result.`
      : data.confidence_type;
    $('#confidenceValue').textContent = percent(data.confidence);
    $('#confidenceCaption').textContent = abstained ? 'top score' : 'model score';

    renderUnderstanding(data);
    renderAssistant(data);

    const ranked = Object.entries(data.class_scores || {})
      .map(([label, score]) => ({ label, score }))
      .sort((left, right) => right.score - left.score);
    $('#ranking').innerHTML = bars(data.top_predictions);
    $('#allRanking').innerHTML = bars(ranked);
    $('#allScores').open = false;
    $('#allScores').hidden = ranked.length <= data.top_predictions.length;

    renderExplanation(data);
    renderPolicy(data);

    $('#resultModel').textContent = `${data.model} · ${data.model_version}`;
    $('#latency').textContent = `${Math.round(data.latency_ms).toLocaleString()} ms`;
    $('#requestId').textContent = `ID ${data.request_id.slice(0, 8)}`;
    $('#feedbackStatus').textContent = '';
    document.querySelectorAll('#feedbackPanel button').forEach((button) => { button.disabled = false; });
    resultCard.hidden = false;
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const statement = statementInput.value.trim();
    resetOutput();
    if (!statement) {
      showMessage(errorCard, 'Enter a statement before analysing.');
      statementInput.focus();
      return;
    }
    setBusy(predictBtn, true, IDLE_LABEL, modelSelect.value === 'contextsense' ? 'Running 3 models…' : 'Analysing…');
    try {
      const data = await postJson('/api/v1/predict', {
        statement,
        model: modelSelect.value,
        session_id: sessionId,
        use_assistant: assistantToggle.checked,
      });
      renderResult(data);
      const flagged = window.CS.showSafety(crisisCard, data.safety);
      (flagged ? crisisCard : resultCard).scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      if (!flagged) $('#resultLabel').focus({ preventScroll: true });
    } catch (error) {
      showMessage(errorCard, error.message);
    } finally {
      setBusy(predictBtn, false, IDLE_LABEL);
      predictBtn.disabled = modelSelect.disabled;
    }
  });

  $('#clearBtn').addEventListener('click', () => {
    statementInput.value = '';
    updateCounter();
    resetOutput();
    statementInput.focus();
  });

  $('#feedbackPanel').addEventListener('click', async (event) => {
    const button = event.target.closest('button[data-helpful]');
    if (!button || !latestRequestId) return;
    try {
      await postJson('/api/v1/feedback', { request_id: latestRequestId, helpful: button.dataset.helpful === 'true' });
      $('#feedbackStatus').textContent = 'Thanks — only this rating was stored, never your text.';
      document.querySelectorAll('#feedbackPanel button').forEach((item) => { item.disabled = true; });
    } catch (error) {
      $('#feedbackStatus').textContent = error.message;
    }
  });

  initialize();
})();
