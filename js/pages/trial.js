/**
 * Trial page renderer.
 * Shows the prompt banner, 4-up synchronized video player, and trial navigation.
 */

import { SyncPlayer }                from '../components/syncPlayer.js';
import { escapeHtml, showToast }     from '../utils.js';

/** Currently active SyncPlayer instance — destroyed on navigation. */
let _activePlayer = null;

/**
 * Render a single trial page.
 *
 * @param {HTMLElement} container
 * @param {Object}      config      Full site config
 * @param {number}      trialId     1-based trial ID
 */
export function renderTrial(container, config, trialId) {
  // Destroy previous player if any
  if (_activePlayer) {
    _activePlayer.destroy();
    _activePlayer = null;
  }

  const { site, methods, trials } = config;
  const trial = trials.find(t => t.id === trialId);

  if (!trial) {
    container.innerHTML = `
      <div class="container" style="padding:4rem 0;text-align:center">
        <h2>Trial not found</h2>
        <p style="margin-top:0.5rem;color:var(--text-muted)">Trial ID ${trialId} does not exist.</p>
        <a href="#" class="btn btn-primary" style="margin-top:1.5rem;display:inline-flex">← Back to Home</a>
      </div>
    `;
    return;
  }

  const promptInterval = trial.promptInterval || 10;

  container.innerHTML = '';

  // ── Page Header ─────────────────────────────────────────
  const header = document.createElement('div');
  header.className = 'trial-page-header';
  header.innerHTML = `
    <div class="container">
      <div class="trial-breadcrumb">
        <a href="#">Home</a>
        <span class="sep">›</span>
        <a href="#trials">Trials</a>
        <span class="sep">›</span>
        <span>Trial ${trial.id}</span>
      </div>
      <div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:1rem">
        <div>
          <h1 class="trial-page-title">
            <span style="color:var(--text-muted);font-size:0.65em;font-weight:500">Trial ${trial.id} /</span>
            ${escapeHtml(trial.title)}
          </h1>
          ${trial.description ? `<p class="trial-page-desc">${escapeHtml(trial.description)}</p>` : ''}
        </div>
        <button class="copy-link-btn" id="copy-link-btn" title="Copy link to this trial">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
          Copy link
        </button>
      </div>
    </div>
  `;
  container.appendChild(header);

  // Copy link button
  header.querySelector('#copy-link-btn')?.addEventListener('click', () => {
    const url = `${location.origin}${location.pathname}#trial/${trial.id}`;
    navigator.clipboard.writeText(url).then(() => {
      showToast('Link copied!');
    }).catch(() => {
      showToast(`${url}`);
    });
  });

  // ── Prompt Banner ────────────────────────────────────────
  const promptBanner = document.createElement('div');
  promptBanner.className = 'prompt-banner';
  promptBanner.innerHTML = `
    <div class="prompt-banner-inner container">
      <span class="prompt-segment-label" id="prompt-seg-label">Prompt 1 / 6</span>
      <span class="prompt-text" id="prompt-text">${escapeHtml(trial.prompts[0] || '')}</span>
      <div class="prompt-indicators" id="prompt-dots" aria-hidden="true">
        ${trial.prompts.map((_, i) => `<span class="prompt-dot${i === 0 ? ' active' : ''}"></span>`).join('')}
      </div>
    </div>
  `;
  container.appendChild(promptBanner);

  // ── Player Container ─────────────────────────────────────
  const playerSection = document.createElement('div');
  playerSection.className = 'sync-player';
  const playerInner = document.createElement('div');
  playerInner.className = 'container';
  playerSection.appendChild(playerInner);
  container.appendChild(playerSection);

  // Prompt update callback
  function onPromptChange(idx) {
    const labelEl = document.getElementById('prompt-seg-label');
    const textEl  = document.getElementById('prompt-text');
    const dotsEl  = document.getElementById('prompt-dots');

    const safeidx = Math.max(0, Math.min(idx, trial.prompts.length - 1));

    if (labelEl) labelEl.textContent = `Prompt ${safeidx + 1} / ${trial.prompts.length}`;
    if (textEl)  {
      textEl.style.opacity = '0';
      requestAnimationFrame(() => {
        textEl.textContent = trial.prompts[safeidx] || '';
        textEl.style.opacity = '1';
        textEl.style.transition = 'opacity 0.2s ease';
      });
    }

    if (dotsEl) {
      dotsEl.querySelectorAll('.prompt-dot').forEach((dot, i) => {
        dot.classList.toggle('passed', i < safeidx);
        dot.classList.toggle('active', i === safeidx);
      });
    }
  }

  // Create player
  _activePlayer = new SyncPlayer({
    container: playerInner,
    trial,
    methods,
    baseUrl: site.baseUrl || '',
    onPromptChange,
  });

  // ── Trial Navigation Strip ───────────────────────────────
  const navStrip = document.createElement('div');
  navStrip.innerHTML = `
    <div class="container">
      <div class="trial-nav-strip">
        ${trial.id > 1
          ? `<a class="trial-nav-btn" href="#trial/${trial.id - 1}">← Trial ${trial.id - 1}</a>`
          : `<span class="trial-nav-btn disabled">← Previous</span>`}

        <div class="trial-nav-center">
          ${trials.map(t => `
            <a class="trial-nav-pill${t.id === trial.id ? ' active' : ''}"
               href="#trial/${t.id}"
               title="${escapeHtml(t.title)}"
               aria-label="Trial ${t.id}">${t.id}</a>
          `).join('')}
        </div>

        ${trial.id < trials.length
          ? `<a class="trial-nav-btn" href="#trial/${trial.id + 1}">Trial ${trial.id + 1} →</a>`
          : `<span class="trial-nav-btn disabled">Next →</span>`}
      </div>
    </div>
    <div class="divider"></div>
  `;
  container.appendChild(navStrip);

  // ── Scroll to top of content ─────────────────────────────
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
