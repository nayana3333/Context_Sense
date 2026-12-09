/* Tabs for the Single / Compare / Batch workspace, following the WAI-ARIA tabs pattern. */
(() => {
  const tabs = [...document.querySelectorAll('[data-mode]')];
  const panels = [...document.querySelectorAll('[data-workspace-panel]')];
  const valid = new Set(tabs.map((tab) => tab.dataset.mode));

  function activate(mode, updateAddress = true) {
    const selected = valid.has(mode) ? mode : 'single';
    tabs.forEach((tab) => {
      const isSelected = tab.dataset.mode === selected;
      tab.setAttribute('aria-selected', String(isSelected));
      tab.tabIndex = isSelected ? 0 : -1;
    });
    panels.forEach((panel) => { panel.hidden = panel.dataset.workspacePanel !== selected; });
    if (updateAddress) window.history.replaceState({ mode: selected }, '', selected === 'single' ? '/' : `/?mode=${selected}`);
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activate(tab.dataset.mode));
    tab.addEventListener('keydown', (event) => {
      const moves = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 };
      if (!(event.key in moves)) return;
      event.preventDefault();
      const next = tabs[(moves[event.key] + tabs.length) % tabs.length];
      activate(next.dataset.mode);
      next.focus();
    });
  });

  activate(new URLSearchParams(window.location.search).get('mode') || 'single', false);
})();
