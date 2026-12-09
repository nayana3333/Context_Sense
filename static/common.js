/* Shared helpers for every page. Exposes a single global, `CS`, so the page scripts stay small. */
(() => {
  const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' };
  const escapeHtml = (value) => String(value ?? '').replace(/[&<>'"]/g, (character) => ESCAPES[character]);
  const percent = (value, digits = 0) => `${(Number(value) * 100).toFixed(digits)}%`;
  const decimal = (value, digits = 4) => Number(value).toFixed(digits);
  const humanize = (value) => String(value ?? '').replaceAll('_', ' ');
  const number = (value) => Number(value).toLocaleString();

  /** fetch + JSON with a timeout and errors a person can act on. */
  async function requestJson(url, options = {}) {
    const { timeout = 90000, ...init } = options;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(url, {
        ...init,
        signal: controller.signal,
        headers: { ...(init.body ? { 'Content-Type': 'application/json' } : {}), ...(init.headers || {}) },
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const error = new Error(payload.error?.message || `Request failed (${response.status}).`);
        error.status = response.status;
        error.code = payload.error?.code;
        throw error;
      }
      return payload;
    } catch (error) {
      if (error.name === 'AbortError') {
        throw new Error('The request took too long. The models may still be loading — please try again in a moment.');
      }
      if (error instanceof TypeError) {
        throw new Error('Could not reach the server. Check your connection and try again.');
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  const postJson = (url, body, options = {}) => requestJson(url, { method: 'POST', body: JSON.stringify(body), ...options });

  // Health and benchmark data are needed by several panels; fetch each once and share the promise.
  const cached = {};
  const once = (key, url) => (cached[key] ??= requestJson(url).catch((error) => { delete cached[key]; throw error; }));
  const getHealth = () => once('health', '/api/v1/health');
  const getMetrics = () => once('metrics', '/api/v1/metrics');

  /** Toggle a button between its idle and working label without losing the arrow glyph. */
  function setBusy(button, busy, idleLabel, workingLabel) {
    button.disabled = busy;
    button.classList.toggle('loading', busy);
    button.setAttribute('aria-busy', String(busy));
    const label = button.querySelector('.button-label');
    if (label) label.textContent = busy ? workingLabel : idleLabel;
  }

  function showMessage(element, text) {
    element.textContent = text;
    element.hidden = false;
  }

  function hideAll(...elements) {
    elements.forEach((element) => { element.hidden = true; });
  }

  /** Crisis banner shared by the single, compare and batch views. */
  function showSafety(element, safety, lead = 'You deserve immediate human support.') {
    if (!safety?.high_risk_language) { element.hidden = true; return false; }
    const resources = (safety.resources || [])
      .map((resource) => `<li>${escapeHtml(resource.name)}: <strong>${escapeHtml(resource.contact)}</strong></li>`)
      .join('');
    element.innerHTML = `<strong>${escapeHtml(lead)}</strong><p>${escapeHtml(safety.action || safety.message)}</p>${resources ? `<ul class="crisis-resources">${resources}</ul>` : ''}`;
    element.hidden = false;
    return true;
  }

  function bindCounter(textarea, output, limit, formatter) {
    const update = () => {
      output.textContent = formatter ? formatter(textarea.value, limit) : `${textarea.value.length.toLocaleString()} / ${limit.toLocaleString()}`;
    };
    textarea.addEventListener('input', update);
    update();
    return update;
  }

  function bindExamples(selector, textarea) {
    document.querySelectorAll(selector).forEach((button) => {
      button.addEventListener('click', () => {
        const [attribute] = Object.keys(button.dataset);
        textarea.value = button.dataset[attribute];
        textarea.dispatchEvent(new Event('input'));
        textarea.focus();
      });
    });
  }

  /** Ctrl/Cmd+Enter submits the form from inside its textarea. */
  function submitOnShortcut(textarea, form) {
    textarea.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        form.requestSubmit();
      }
    });
  }

  /** Models a visitor can pick: enabled on this deployment (hidden otherwise), disabled if they failed to load. */
  function selectableModels(health, { includeEnsemble = true } = {}) {
    return health.models.filter((model) => model.enabled !== false && (includeEnsemble || model.id !== 'contextsense'));
  }

  function fillModelSelect(select, models, preferred) {
    select.innerHTML = models.map((model) => {
      const note = model.available ? '' : ' — unavailable';
      return `<option value="${escapeHtml(model.id)}" ${model.available ? '' : 'disabled'}>${escapeHtml(model.name + note)}</option>`;
    }).join('');
    const usable = models.filter((model) => model.available);
    const choice = usable.find((model) => model.id === preferred) || usable[0];
    if (choice) select.value = choice.id;
    select.disabled = !choice;
    return Boolean(choice);
  }

  async function renderSystemStatus() {
    const status = document.querySelector('#systemStatus');
    if (!status) return;
    const text = status.querySelector('span');
    try {
      const health = await getHealth();
      const components = health.models.filter((model) => model.id !== 'contextsense' && model.enabled !== false);
      const ready = components.filter((model) => model.available).length;
      status.classList.toggle('degraded', ready < components.length);
      text.textContent = `${ready}/${components.length} models ready`;
    } catch {
      status.classList.add('degraded');
      text.textContent = 'Service unreachable';
    }
  }

  window.CS = {
    escapeHtml, percent, decimal, humanize, number,
    requestJson, postJson, getHealth, getMetrics,
    setBusy, showMessage, hideAll, showSafety,
    bindCounter, bindExamples, submitOnShortcut,
    selectableModels, fillModelSelect,
  };

  renderSystemStatus();
})();
