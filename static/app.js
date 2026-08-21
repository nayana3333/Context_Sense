const form = document.querySelector('#predictionForm');
const statementInput = document.querySelector('#statement');
const modelSelect = document.querySelector('#model');
const predictBtn = document.querySelector('#predictBtn');
const resultCard = document.querySelector('#resultCard');
const errorCard = document.querySelector('#errorCard');
const crisisCard = document.querySelector('#crisisCard');
const clarificationCard = document.querySelector('#clarificationCard');
const characterCount = document.querySelector('#characterCount');
const assistantToggle = document.querySelector('#useAssistant');
let sessionId = null;
let latestRequestId = null;

const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
}[character]));

function showError(message) {
  errorCard.textContent = message;
  errorCard.hidden = false;
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error?.message || `Request failed (${response.status})`);
  return payload;
}

async function initialize() {
  try {
    const [health, metrics, conversation] = await Promise.all([
      requestJson('/api/v1/health'),
      requestJson('/api/v1/metrics'),
      requestJson('/api/v1/conversations', { method: 'POST' }),
    ]);
    sessionId = conversation.session_id;
    assistantToggle.disabled = !health.assistant?.configured;
    document.querySelector('#assistantHelp').textContent = health.assistant?.configured
      ? `Opt in to send this statement to ${health.assistant.provider} (${health.assistant.requested_model}).`
      : 'OpenRouter is not configured; local inference remains available.';
    const availableCount = health.models.filter((model) => model.available).length;
    const status = document.querySelector('#systemStatus');
    status.classList.toggle('degraded', health.status !== 'healthy');
    status.innerHTML = `<i></i> ${availableCount}/${health.models.length} models ready`;

    modelSelect.innerHTML = health.models.map((model) => {
      const suffix = model.available ? '' : ' — unavailable';
      return `<option value="${model.id}" ${model.available ? '' : 'disabled'}>${escapeHtml(model.name + suffix)}</option>`;
    }).join('');
    const firstAvailable = health.models.find((model) => model.available);
    if (firstAvailable) modelSelect.value = firstAvailable.id;
    predictBtn.disabled = !firstAvailable;

    const statusByName = Object.fromEntries(health.models.map((model) => [model.name, model]));
    document.querySelector('#metricsGrid').innerHTML = metrics.models.map((metric, index) => {
      const runtime = statusByName[metric.model];
      return `<article class="metric ${index === 0 ? 'metric-best' : ''}">
        <div class="metric-title"><strong>${escapeHtml(metric.model)}</strong><span class="runtime ${runtime?.available ? 'ready' : ''}">${runtime?.available ? 'runtime ready' : 'benchmark only'}</span></div>
        <div class="primary-score"><span>${metric.macro_f1.toFixed(4)}</span><small>macro-F1</small></div>
        <dl><div><dt>Accuracy</dt><dd>${metric.accuracy.toFixed(4)}</dd></div><div><dt>Kappa</dt><dd>${metric.cohen_kappa.toFixed(4)}</dd></div></dl>
      </article>`;
    }).join('');
  } catch (error) {
    showError(`Could not load service metadata: ${error.message}`);
  }
}

statementInput.addEventListener('input', () => {
  characterCount.textContent = `${statementInput.value.length.toLocaleString()} / 5,000`;
});

document.querySelectorAll('[data-example]').forEach((button) => {
  button.addEventListener('click', () => {
    statementInput.value = button.dataset.example;
    characterCount.textContent = `${statementInput.value.length.toLocaleString()} / 5,000`;
    statementInput.focus();
  });
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const statement = statementInput.value.trim();
  errorCard.hidden = true;
  crisisCard.hidden = true;
  clarificationCard.hidden = true;
  resultCard.hidden = true;
  document.querySelector('#assistantPanel').hidden = true;
  if (!statement) return showError('Enter a statement before running inference.');

  predictBtn.disabled = true;
  predictBtn.classList.add('loading');
  predictBtn.querySelector('span').textContent = 'Running…';
  try {
    const data = await requestJson('/api/v1/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        statement,
        model: modelSelect.value,
        session_id: sessionId,
        use_assistant: assistantToggle.checked,
      }),
    });
    latestRequestId = data.request_id;
    document.querySelector('#resultLabel').textContent = data.decision?.presented_label || 'Needs clarification';
    const percent = Math.round(data.confidence * 100);
    document.querySelector('#confidenceValue').textContent = `${percent}%`;
    document.querySelector('#confidenceNote').textContent = data.confidence_type;
    const understanding = data.understanding || {};
    document.querySelector('#understandingMeta').innerHTML = [
      understanding.language?.name,
      understanding.intent?.replaceAll('_', ' '),
      `${data.uncertainty?.confidence_band || 'unknown'} confidence`,
    ].filter(Boolean).map((item) => `<span>${escapeHtml(item)}</span>`).join('');
    document.querySelector('#themeList').innerHTML = (understanding.themes || []).length
      ? understanding.themes.map((item) => `<span>${escapeHtml(item.theme.replaceAll('_', ' '))}</span>`).join('')
      : '<span class="empty-term">No strong theme extracted.</span>';
    document.querySelector('#uncertaintyNote').textContent = data.uncertainty?.message || '';
    if (understanding.clarification?.needed) {
      clarificationCard.innerHTML = `<strong>Clarification suggested</strong><p>${escapeHtml(understanding.clarification.question)}</p>`;
      clarificationCard.hidden = false;
    }
    const assistantPanel = document.querySelector('#assistantPanel');
    if (['available', 'safety_fallback'].includes(data.assistant?.status)) {
      document.querySelector('#assistantModel').textContent = data.assistant.model;
      document.querySelector('#assistantSummary').textContent = data.assistant.summary;
      document.querySelector('#assistantResponse').textContent = data.assistant.supportive_response;
      document.querySelector('#assistantSteps').innerHTML = (data.assistant.suggested_next_steps || [])
        .map((step) => `<li>${escapeHtml(step)}</li>`).join('');
      document.querySelector('#assistantDisclaimer').textContent = data.assistant.disclaimer;
      assistantPanel.hidden = false;
    } else if (data.assistant?.status === 'unavailable') {
      document.querySelector('#assistantModel').textContent = 'Fallback active';
      document.querySelector('#assistantSummary').textContent = data.assistant.message;
      document.querySelector('#assistantResponse').textContent = data.assistant.fallback;
      document.querySelector('#assistantSteps').innerHTML = '';
      document.querySelector('#assistantDisclaimer').textContent = '';
      assistantPanel.hidden = false;
    }
    document.querySelector('#ranking').innerHTML = data.top_predictions.map((item) => `<div>
      <span>${escapeHtml(item.label)}</span><progress max="1" value="${Number(item.score)}" aria-label="${escapeHtml(item.label)} score"></progress><strong>${Math.round(item.score * 100)}%</strong>
    </div>`).join('');
    document.querySelector('#explanationMethod').textContent = data.explanation.method;
    const terms = data.explanation.top_terms || [];
    document.querySelector('#termList').innerHTML = terms.length
      ? terms.map((item) => `<span>${escapeHtml(item.term)} <small>${item.contribution > 0 ? '+' : ''}${item.contribution}</small></span>`).join('')
      : '<span class="empty-term">Token-level explanation is not enabled for this model.</span>';
    const policyPanel = document.querySelector('#policyPanel');
    if (data.decision_policy) {
      const readablePolicy = data.decision_policy.name.replaceAll('_', ' ');
      document.querySelector('#policyName').textContent = `${readablePolicy}${data.decision_policy.transparent_override ? ' · short-text correction applied' : ''}`;
      document.querySelector('#constituentList').innerHTML = data.decision_policy.constituent_predictions
        .map((item) => `<span><strong>${escapeHtml(item.model)}</strong> ${escapeHtml(item.label)} · ${Math.round(item.score * 100)}%</span>`)
        .join('');
      policyPanel.hidden = false;
    } else {
      policyPanel.hidden = true;
    }
    document.querySelector('#resultModel').textContent = `${data.model} · ${data.model_version}`;
    document.querySelector('#latency').textContent = `${data.latency_ms} ms`;
    document.querySelector('#requestId').textContent = `ID ${data.request_id.slice(0, 8)}`;
    document.querySelector('#feedbackStatus').textContent = '';
    document.querySelectorAll('#feedbackPanel button').forEach((button) => { button.disabled = false; });
    resultCard.hidden = false;
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    if (data.safety.high_risk_language) {
      const resources = data.safety.resources.map((resource) => `${escapeHtml(resource.name)}: <strong>${escapeHtml(resource.contact)}</strong>`).join(' · ');
      crisisCard.innerHTML = `<strong>You deserve immediate human support.</strong><p>${escapeHtml(data.safety.action)}</p><p>${resources}</p>`;
      crisisCard.hidden = false;
    }
  } catch (error) {
    showError(error.message);
  } finally {
    predictBtn.disabled = false;
    predictBtn.classList.remove('loading');
    predictBtn.querySelector('span').textContent = 'Run inference';
  }
});

document.querySelector('#feedbackPanel').addEventListener('click', async (event) => {
  const button = event.target.closest('button[data-helpful]');
  if (!button || !latestRequestId) return;
  try {
    await requestJson('/api/v1/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_id: latestRequestId, helpful: button.dataset.helpful === 'true' }),
    });
    document.querySelector('#feedbackStatus').textContent = 'Thank you—only this rating was stored.';
    document.querySelectorAll('#feedbackPanel button').forEach((item) => { item.disabled = true; });
  } catch (error) {
    showError(error.message);
  }
});

initialize();
