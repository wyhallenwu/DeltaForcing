/**
 * Trial page — sticky prompt banner, sync player, navigation strip.
 */

import { SyncPlayer }           from '../components/syncPlayer.js';
import { escapeHtml, showToast } from '../utils.js';

let _activePlayer = null;

export function renderTrial(container, config, trialId) {
  // Destroy previous player
  _activePlayer?.destroy();
  _activePlayer = null;

  const { methods, trials } = config;
  const trial = trials.find(t => t.id === trialId);

  if (!trial) {
    container.innerHTML = `
      <div class="container" style="padding:4rem 0;text-align:center">
        <h2>Trial not found</h2>
        <p style="margin-top:.5rem;color:var(--text-muted)">No trial with id ${trialId}.</p>
        <a href="#" class="btn btn-primary" style="margin-top:1.5rem;display:inline-flex">← Home</a>
      </div>`;
    return;
  }

  container.innerHTML = '';

  // ── Page header ────────────────────────────────────────────
  container.appendChild(renderHeader(trial, trials));

  // ── Sticky prompt banner ───────────────────────────────────
  const banner = renderBanner(trial);
  container.appendChild(banner);

  // ── Player section ─────────────────────────────────────────
  const playerSection = document.createElement('div');
  playerSection.className = 'sync-player';
  const playerInner = document.createElement('div');
  playerInner.className = 'container';
  playerSection.appendChild(playerInner);
  container.appendChild(playerSection);

  // Prompt-change callback updates the banner
  function onPromptChange(idx) {
    const safeIdx = Math.max(0, Math.min(idx, trial.prompts.length - 1));
    const labelEl = document.getElementById('prompt-seg-label');
    const textEl  = document.getElementById('prompt-text');
    const dotsEl  = document.getElementById('prompt-dots');

    if (labelEl) labelEl.textContent = `Prompt ${safeIdx + 1} / ${trial.prompts.length}`;
    if (textEl) {
      textEl.style.opacity = '0';
      requestAnimationFrame(() => {
        textEl.textContent  = trial.prompts[safeIdx] ?? '';
        textEl.style.opacity = '1';
        textEl.style.transition = 'opacity 0.2s ease';
      });
    }
    if (dotsEl) {
      dotsEl.querySelectorAll('.prompt-dot').forEach((dot, i) => {
        dot.classList.toggle('passed', i < safeIdx);
        dot.classList.toggle('active', i === safeIdx);
      });
    }
  }

  _activePlayer = new SyncPlayer({ container: playerInner, trial, methods, onPromptChange });

  // ── Trial navigation strip ─────────────────────────────────
  container.appendChild(renderNavStrip(trial, trials));

  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ── Header ────────────────────────────────────────────────────

function renderHeader(trial, trials) {
  const div = document.createElement('div');
  div.className = 'trial-page-header';
  div.innerHTML = `
    <div class="container">
      <div class="trial-breadcrumb">
        <a href="#">Home</a><span class="sep">›</span>
        <a href="#trials">Trials</a><span class="sep">›</span>
        <span>Trial ${trial.id}</span>
      </div>
      <div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:1rem">
        <div>
          <h1 class="trial-page-title">
            <span style="color:var(--text-muted);font-size:.65em;font-weight:500">Trial ${trial.id} /</span>
            ${escapeHtml(trial.title)}
          </h1>
          ${trial.description ? `<p class="trial-page-desc">${escapeHtml(trial.description)}</p>` : ''}
        </div>
        <button class="copy-link-btn" id="copy-link-btn" title="Copy link to this trial">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
          Copy link
        </button>
      </div>
    </div>`;

  div.querySelector('#copy-link-btn')?.addEventListener('click', () => {
    const url = `${location.origin}${location.pathname}#trial/${trial.id}`;
    navigator.clipboard.writeText(url)
      .then(()  => showToast('Link copied!'))
      .catch(()  => showToast(url));
  });

  return div;
}

// ── Prompt banner ────────────────────────────────────────────

function renderBanner(trial) {
  const div = document.createElement('div');
  div.className = 'prompt-banner';
  div.innerHTML = `
    <div class="prompt-banner-inner container">
      <span class="prompt-segment-label" id="prompt-seg-label">Prompt 1 / ${trial.prompts.length}</span>
      <span class="prompt-text" id="prompt-text">${escapeHtml(trial.prompts[0] ?? '')}</span>
      <div class="prompt-indicators" id="prompt-dots" aria-hidden="true">
        ${trial.prompts.map((_, i) =>
          `<span class="prompt-dot${i === 0 ? ' active' : ''}"></span>`
        ).join('')}
      </div>
    </div>`;
  return div;
}

// ── Navigation strip ──────────────────────────────────────────

function renderNavStrip(trial, trials) {
  const prevTrial = trials[trials.indexOf(trial) - 1];
  const nextTrial = trials[trials.indexOf(trial) + 1];

  const pills = trials.map(t => `
    <a class="trial-nav-pill${t.id === trial.id ? ' active' : ''}"
       href="#trial/${t.id}" title="${escapeHtml(t.title)}">${t.id}</a>
  `).join('');

  const div = document.createElement('div');
  div.innerHTML = `
    <div class="container">
      <div class="trial-nav-strip">
        ${prevTrial
          ? `<a class="trial-nav-btn" href="#trial/${prevTrial.id}">← Trial ${prevTrial.id}</a>`
          : `<span class="trial-nav-btn disabled">← Previous</span>`}
        <div class="trial-nav-center">${pills}</div>
        ${nextTrial
          ? `<a class="trial-nav-btn" href="#trial/${nextTrial.id}">Trial ${nextTrial.id} →</a>`
          : `<span class="trial-nav-btn disabled">Next →</span>`}
      </div>
    </div>
    <div class="divider"></div>`;
  return div;
}
