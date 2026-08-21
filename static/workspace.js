const modeButtons = [...document.querySelectorAll('[data-mode]')];
const modePanels = [...document.querySelectorAll('[data-workspace-panel]')];
const validModes = new Set(modeButtons.map((button) => button.dataset.mode));

function activateMode(mode, updateAddress = true) {
  const selectedMode = validModes.has(mode) ? mode : 'single';
  modeButtons.forEach((button) => {
    const selected = button.dataset.mode === selectedMode;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  modePanels.forEach((panel) => { panel.hidden = panel.dataset.workspacePanel !== selectedMode; });
  if (updateAddress) {
    const url = selectedMode === 'single' ? '/' : `/?mode=${selectedMode}`;
    window.history.replaceState({ mode: selectedMode }, '', url);
  }
}

modeButtons.forEach((button, index) => {
  button.addEventListener('click', () => activateMode(button.dataset.mode));
  button.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const direction = event.key === 'ArrowRight' ? 1 : -1;
    const next = modeButtons[(index + direction + modeButtons.length) % modeButtons.length];
    activateMode(next.dataset.mode);
    next.focus();
  });
});

activateMode(new URLSearchParams(window.location.search).get('mode') || 'single', false);
