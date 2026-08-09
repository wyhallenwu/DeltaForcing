/**
 * App entry point — loads config.json, adapts its schema, then initializes
 * navigation, dark mode, and the hash-based router.
 *
 * config.json schema (raw)         → internal app schema
 * ─────────────────────────────────────────────────────────
 * trial.trial_id  "trial_01"       → trial.id = 1  (numeric from string)
 * trial.videos[].model_id          → video.methodId
 * trial.videos[].video_path        → video.src  (public/ prefix added)
 * trial.prompts[]                  → trial.prompts[]
 *
 * site / paper / methods sections in config.json are passed through as-is.
 *
 * Routing (hash-based, works on GitHub Pages):
 *   #           → Home page
 *   #trials     → Home page, scrolled to trial gallery
 *   #trial/N    → Trial page for trial with id = N
 */

import { renderHome  } from './pages/home.js';
import { renderTrial } from './pages/trial.js';
import { applyDarkMode, systemPrefersDark } from './utils.js';

// ── Boot ────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  initDarkMode();

  // Show loader while fetching config
  const appEl = document.getElementById('app');

  let config;
  try {
    config = await loadConfig();
  } catch (err) {
    if (appEl) appEl.innerHTML = `
      <div style="padding:4rem 2rem;text-align:center;color:var(--danger)">
        <h2>Failed to load config.json</h2>
        <p style="margin-top:0.5rem;font-size:0.875rem;color:var(--text-muted)">${err.message}</p>
        <p style="margin-top:0.5rem;font-size:0.8rem;color:var(--text-muted)">
          Make sure you are serving the site over HTTP (not file://).<br>
          Run: <code>python3 -m http.server 8080</code> from the repo root.
        </p>
      </div>
    `;
    return;
  }

  initMeta(config);
  initNav(config);
  initFooter(config);
  route(config);

  window.addEventListener('hashchange', () => route(config));
});

// ── Config loading & adaptation ──────────────────────────────

/**
 * Fetch config.json and adapt it to the internal schema used by all
 * page/component modules.
 *
 * Video path rule:
 *   config.json stores paths as /videos/…  (relative to public/)
 *   We prepend "public" so the browser resolves them from the repo root:
 *   /videos/ours/ours-1.mp4  →  public/videos/ours/ours-1.mp4
 *
 *   On GitHub Pages the full URL becomes:
 *   https://user.github.io/{baseUrl}/public/videos/ours/ours-1.mp4
 */
async function loadConfig() {
  const res = await fetch('config.json');
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching config.json`);
  const raw = await res.json();
  return adaptConfig(raw);
}

function adaptConfig(raw) {
  const site    = raw.site    || {};
  const paper   = raw.paper   || {};
  const methods = raw.methods || [];

  const trials = (raw.trials || []).map((t, index) => {
    // Extract numeric id from "trial_01" → 1, "trial_37" → 37
    const numStr = t.trial_id.replace(/\D/g, '');
    const num    = parseInt(numStr, 10) || (index + 1);

    // Map videos: reorder to match methods array order, add public/ prefix
    const methodOrder = methods.map(m => m.id);
    const videosByMethod = Object.fromEntries(
      t.videos.map(v => [v.model_id, v])
    );
    const orderedVideos = methodOrder
      .filter(id => videosByMethod[id])
      .map(id => {
        const v = videosByMethod[id];
        return {
          methodId: v.model_id,
          // /videos/... → public/videos/... for static GitHub Pages hosting
          src:      'public' + v.video_path,
          poster:   null,
        };
      });

    // Auto-generate a short title from the first prompt (first ~7 words)
    const firstPrompt = t.prompts?.[0] || '';
    const autoTitle   = firstPrompt.split(' ').slice(0, 7).join(' ') + (firstPrompt.split(' ').length > 7 ? '…' : '');

    return {
      id:             num,
      trialId:        t.trial_id,          // original string id, e.g. "trial_01"
      title:          `Trial ${num}`,
      description:    autoTitle,
      promptInterval: t.promptInterval || 10,
      prompts:        t.prompts || [],
      videos:         orderedVideos,
    };
  });

  return { site, paper, methods, trials };
}

// ── Meta tags ────────────────────────────────────────────────
function initMeta(config) {
  const { site, paper } = config;
  document.title = `${site.title || 'Delta Forcing'} — ${paper.subtitle || 'Research Demo'}`;
  setMeta('description', paper.abstract?.slice(0, 160) || site.description || '');
  setMeta('og:title',    paper.title || site.title || '');
  setMeta('og:description', paper.abstract?.slice(0, 160) || '');
}

function setMeta(name, content) {
  if (!content) return;
  const el = document.querySelector(`meta[name="${name}"], meta[property="${name}"]`);
  if (el) el.setAttribute('content', content);
}

// ── Dark Mode ────────────────────────────────────────────────
function initDarkMode() {
  const stored = localStorage.getItem('df-dark-mode');
  const dark   = stored !== null ? stored === 'true' : systemPrefersDark();
  applyDarkMode(dark);

  document.getElementById('dark-mode-toggle')?.addEventListener('click', () => {
    const isDark = document.documentElement.classList.contains('dark');
    applyDarkMode(!isDark);
    localStorage.setItem('df-dark-mode', String(!isDark));
  });
}

// ── Navigation ───────────────────────────────────────────────
function initNav(config) {
  document.getElementById('nav-logo-link')?.addEventListener('click', (e) => {
    e.preventDefault();
    window.location.hash = '';
  });

  const navLinks = document.getElementById('nav-trial-links');
  if (!navLinks) return;

  // Home
  const homeLink = document.createElement('a');
  homeLink.className = 'nav-link';
  homeLink.href = '#';
  homeLink.textContent = 'Home';
  homeLink.addEventListener('click', (e) => { e.preventDefault(); window.location.hash = ''; });
  navLinks.appendChild(homeLink);

  // All Trials
  const trialsLink = document.createElement('a');
  trialsLink.className = 'nav-link';
  trialsLink.href = '#trials';
  trialsLink.textContent = 'All Trials';
  trialsLink.addEventListener('click', (e) => {
    e.preventDefault();
    const h = window.location.hash.replace('#', '');
    if (!h || h === '' || h === 'trials') {
      document.getElementById('trials')?.scrollIntoView({ behavior: 'smooth' });
    } else {
      window.location.hash = 'trials';
    }
  });
  navLinks.appendChild(trialsLink);

  // Per-trial links
  config.trials.forEach(trial => {
    const a = document.createElement('a');
    a.className = 'nav-link';
    a.href = `#trial/${trial.id}`;
    a.textContent = `T${trial.id}`;
    a.title = trial.title;
    a.addEventListener('click', (e) => { e.preventDefault(); window.location.hash = `trial/${trial.id}`; });
    navLinks.appendChild(a);
  });

  window.addEventListener('hashchange', () => updateNavActive(config));
  updateNavActive(config);
}

function updateNavActive(config) {
  const hash   = window.location.hash.replace('#', '');
  const isHome = !hash || hash === 'trials';

  document.querySelectorAll('.nav-link').forEach(a => {
    const href = a.getAttribute('href')?.replace('#', '') || '';
    a.classList.toggle('active',
      (isHome && (href === '' || href === 'trials')) ||
      (!isHome && href === hash)
    );
  });
}

// ── Footer ───────────────────────────────────────────────────
function initFooter(config) {
  const { paper } = config;
  const el = document.getElementById('footer-text');
  if (el) {
    const year = new Date().getFullYear();
    el.innerHTML = `${paper.title || 'Delta Forcing'} &mdash; Research Demo &bull; ${year}`;
  }
  const ghLink = document.getElementById('footer-gh-link');
  if (ghLink && paper.links?.github) {
    ghLink.href = paper.links.github;
    ghLink.style.display = '';
  }
}

// ── Router ───────────────────────────────────────────────────
function route(config) {
  const hash  = window.location.hash.replace('#', '').trim();
  const appEl = document.getElementById('app');
  document.getElementById('initial-loader')?.remove();
  if (!appEl) return;

  const trialMatch = hash.match(/^trial\/(\d+)$/);
  if (trialMatch) {
    renderTrial(appEl, config, parseInt(trialMatch[1], 10));
    updateNavActive(config);
    return;
  }

  renderHome(appEl, config);
  updateNavActive(config);

  if (hash === 'trials') {
    requestAnimationFrame(() => {
      document.getElementById('trials')?.scrollIntoView({ behavior: 'smooth' });
    });
  }
}
